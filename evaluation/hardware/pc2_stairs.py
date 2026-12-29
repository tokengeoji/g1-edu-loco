# Author: Codex (IIC)
"""PC2 diagnostic for the frozen stopped-entry controller. No command transport."""
import argparse
from collections import deque
from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import threading
import time

import numpy as np

if __package__:
    from .b0_replay import B0, MODEL, frames, normalized
else:
    from b0_replay import B0, MODEL, frames, normalized
from g1_teleop import stair_sensors
from g1_teleop.stair_sensors import TORSO, depth_pixels
from g1stairs.camera import realsense
from g1stairs.monitoring.telemetry import Receiver, subscribe
from stop_balance import ankle_torque, damp_retraction, equivalent_rest_target

BUNDLE = Path("/workspace/runs/gpu1_u346_f200_settled_20261229.tar")
BUNDLE_SHA = "6e2f727f29c0f4e382c78951b035391d698283329cbc1b9bcf3fce03aa0bd48c"
BUNDLE_BYTES = 5335040
PERIOD_NS = 5_000_000
LAG_NS = 20_000_000
MAX_AGE = 40_000_000

# Independent of telemetry.JOINT_NAMES. Match simulation/policy/rollout.py JOINTS
# to the SDK2 G1JointIndex (example/g1/low_level/g1_ankle_swing_example.cpp, PR).
ACTOR_TO_SDK = (15, 22, 14, 16, 23, 13, 17, 24, 12, 18, 25, 0, 6, 19, 26,
                1, 7, 20, 27, 2, 8, 21, 28, 3, 9, 4, 10, 5, 11)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bundle(path):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size == BUNDLE_BYTES,
            "B0 모델 묶음 경로 또는 크기 불일치")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == BUNDLE_SHA, "B0 모델 묶음 해시 불일치")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar if m.isfile()}


def check_sdk(policy):
    """Test the local HG message layout without creating a channel or enabling a motor."""
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as Message
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_ as State
    from unitree_sdk2py.utils.crc import CRC
    from g1stairs.monitoring.telemetry import JOINT_NAMES

    check_mapping(policy)
    msg, crc = Message(), CRC()
    # Exercise the same HG LowState CRC path as --capture, entirely in memory.
    state = State()
    state.mode_machine, state.mode_pr = 5, 0
    state.crc = crc.Crc(state)
    stair_sensors.check_entry_state(state, crc)
    require(len(msg.motor_cmd) == 35, "G1 HG 슬롯 수 불일치")
    msg.mode_pr, msg.mode_machine = 0, 5
    for j, slot in enumerate(policy.sdk):
        m = msg.motor_cmd[slot]
        # Distinguishable markers for the layout test. The message is never emitted.
        m.q = (j+1)/128.
        m.kp, m.kd = float(policy.kp[j]), float(policy.kd[j])
    msg.crc = crc.Crc(msg)
    copy = type(msg).deserialize(msg.serialize())
    require(crc.Crc(copy) == copy.crc and copy.mode_pr == 0 and copy.mode_machine == 5
            and all(m.mode == 0 for m in copy.motor_cmd), "비활성 HG 메시지 검산 실패")
    for slot, name in enumerate(JOINT_NAMES):
        j = policy.names.index(name+"_joint")
        m = copy.motor_cmd[slot]
        require((m.q, m.kp, m.kd, m.dq, m.tau) ==
                ((j+1)/128., policy.kp[j], policy.kd[j], 0., 0.), "SDK 관절 대응 오류")
    require(all((m.q, m.kp, m.kd, m.dq, m.tau) == (0.,)*5 for m in copy.motor_cmd[29:]),
            "미사용 모터 슬롯 변경")
    return dict(disabled_slots=len(copy.motor_cmd), checked_joints=len(JOINT_NAMES),
                actor_mapping_verified=True, crc_roundtrip=True, lowstate_crc_checked=True)


def check_mapping(policy):
    require(np.array_equal(policy.sdk, ACTOR_TO_SDK), "B0 SDK 관절 순서 불일치")
    # Only the three waist axes change sign in the torso-root training model.
    signs = [-1 if slot in (12, 13, 14) else 1 for slot in ACTOR_TO_SDK]
    require(np.array_equal(policy.sign, signs), "B0 관절 부호 불일치")


def measured(p, q, dq, tau, quat, gyro):
    require(all(x.shape == (n,) and np.isfinite(x).all()
                for x, n in ((q, 29), (dq, 29), (tau, 29), (quat, 4), (gyro, 3))),
            "관절 또는 몸통 IMU 수신 오류")
    require(abs(np.linalg.norm(quat)-1.) <= .02, "몸통 IMU 쿼터니언 오류")
    pos = q[p.sdk]
    for bad, kind in (((pos < p.lower) | (pos > p.upper), "EDU 각도"),
                      ((pos < p.urdf[:, 0]) | (pos > p.urdf[:, 1]), "URDF 각도"),
                      (np.abs(dq[p.sdk]) > p.speed, "속도"),
                      (np.abs(tau[p.sdk]) > p.effort, "추정 토크")):
        if bad.any():
            raise ValueError(f"{kind} 범위 이탈 · {p.names[int(bad.argmax())]}")


class Shadow:
    """First second warms history. A virtual 0.50 m/s request follows for one second."""

    def __init__(self, policy, prior="pose"):
        self.p = policy
        require(prior in ("pose", "load"), "초기 관절 이력 종류 오류")
        self.prior = prior
        self.max_offset = self.max_load = 0.
        self.decisions = self.effort_samples = self.damped = self.changed = 0
        self.goal = self.first = None
        self.first_gap = None
        self.first_axis = None
        self.first_detail = None
        self.peak_step = self.peak_torque_ratio = self.peak_brake = 0.
        self.step_axis = self.load_axis = None
        self.inference = []
        self.max_spin = self.max_speed = 0.
        self.over = 0
        self.fast_steps = 0
        self.peak_target_ratio = 0.

    def observe(self, q, dq, tau, quat, gyro, image=None):
        p = self.p
        measured(p, q, dq, tau, quat, gyro)
        x, v = q[p.sdk], dq[p.sdk]
        if self.decisions <= 50:
            self.max_spin = max(self.max_spin, float(np.linalg.norm(gyro)))
            self.max_speed = max(self.max_speed, float(np.abs(dq).max()))
        if image is not None:
            require(image.shape == (18, 32) and np.isfinite(image).all()
                    and 0. < image.min() <= image.max() <= 1., "깊이 입력 범위 오류")
            t = self.decisions
            if t in (0, 50):
                self.first = image.mean()
            now = time.monotonic_ns()
            previous = None
            if t <= 50:
                # LowState does not expose the built-in walker's last target.
                previous = q
                self.max_load = max(self.max_load, float(np.abs(tau).max()))
                if self.prior == "load":
                    ref = equivalent_rest_target(x, v, tau[p.sdk])
                    require(np.all((ref >= p.lower) & (ref <= p.upper))
                            and np.all((ref >= p.urdf[:, 0]) & (ref <= p.urdf[:, 1])),
                            "하중 환산 입력 범위 이탈")
                    previous = np.empty(29)
                    previous[p.sdk] = ref
                    self.max_offset = max(self.max_offset, float(np.abs(ref-x).max()))
            target = p.step(q, dq, quat, gyro, image, self.first,
                            .5 if t >= 50 else 0., max(0., (t-50)*.02),
                            previous_goal=previous)
            self.decisions += 1
            if t >= 50:
                goal = damp_retraction(target, x, v)
                require(np.isfinite(goal).all() and np.all((goal >= p.lower) & (goal <= p.upper))
                        and np.all((goal >= p.urdf[:, 0]) & (goal <= p.urdf[:, 1])),
                        "보정 후 가상 목표 범위 이탈")
                self.changed += int(not np.array_equal(goal, target))
                delta = abs(goal - (x if self.goal is None else self.goal))
                if self.goal is None:
                    self.first_gap = float(delta.max())
                    j = int(delta.argmax())
                    self.first_axis = p.names[j]
                    # Measured pose is the only available starting point. This
                    # comparison is separate from the target-to-target counts.
                    first_ratios = delta / (.02*p.speed)
                    self.first_ratio = float(first_ratios.max())
                    self.first_speed_axis = p.names[int(first_ratios.argmax())]
                    slot = int(p.sdk[j])
                    self.first_detail = dict(
                        joint=self.first_axis, actor_index=j, sdk_index=slot,
                        actor_sign=int(p.sign[j]), measured_rad=float(x[j]),
                        neutral_rad=float(p.neutral[j]*p.sign[j]), target_rad=float(goal[j]),
                        history_goal_rad=float(previous[slot]),
                        history_action=float(p.history[-1][-1][j]),
                        raw_actor_rad=float((p.neutral[j]+p.scale[j]*p.actor_mean[j])*p.sign[j]),
                        feedback_rad=float(target[j]),
                        pose_to_speed_ratio=float(first_ratios[j]))
                else:
                    ratio = float(np.max(delta/(.02*p.speed)))
                    self.fast_steps += int(ratio > 1.)
                    self.peak_target_ratio = max(self.peak_target_ratio, ratio)
                if delta.max() > self.peak_step:
                    self.peak_step = float(delta.max())
                    self.step_axis = p.names[int(delta.argmax())]
                self.goal = goal
            self.inference.append((time.monotonic_ns()-now)/1.e6)
        if self.goal is None:
            return
        extra = ankle_torque(x[25:], v[25:], p.lower[25:], p.upper[25:])
        require(np.isfinite(extra).all() and np.all(extra*v[25:] <= 1.e-8)
                and abs(extra).max() <= 15., "가상 발목 감쇠 오류")
        torque = p.kp*(self.goal-x)-p.kd*v
        torque[25:] += extra
        ratio = np.abs(torque)/p.effort
        require(np.isfinite(ratio).all(), "가상 PD 계산 오류")
        if not self.effort_samples:
            self.first_detail["pd_ratio"] = float(ratio[self.first_detail["actor_index"]])
        self.effort_samples += 1
        self.over += int(np.any(ratio > 1.))
        self.damped += int(np.any(extra))
        self.peak_brake = max(self.peak_brake, float(abs(extra).max()))
        if ratio.max() > self.peak_torque_ratio:
            self.peak_torque_ratio = float(ratio.max())
            self.load_axis = p.names[int(ratio.argmax())]

    def summary(self, *, entry_fsm_id=None, entry_fsm_mode=None, horizontal=None):
        require(self.decisions > 50 and self.goal is not None, "정책 입력 부족")
        require(all(v is None or type(v) is int for v in (entry_fsm_id, entry_fsm_mode)),
                "기록의 FSM 응답 형식 오류")
        # An Enter-time snapshot cannot establish sustained rest or authorize
        # user control. These physical prerequisites are never inferred here.
        blockers = ["support_unverified", "prior_goal_unverified", "standard_upright_unverified",
                    "return_unverified", "failsafe_unverified", "control_transfer_unverified"]
        if entry_fsm_id != 501:
            blockers.append("fsm_id_unknown" if entry_fsm_id is None else "fsm_id_not_501")
        if entry_fsm_mode != 0:
            blockers.append("fsm_mode_unknown" if entry_fsm_mode is None else "fsm_mode_not_static")
        if self.first_ratio > 1.:
            blockers.append("first_pose_gap_over_20ms_travel")
        if self.fast_steps:
            blockers.append("target_step_over_20ms_travel")
        if self.over:
            blockers.append("unclipped_pd_over_limit")
        # stop_balance.stopped simulation references only. Horizontal odometry
        # and torso IMU cannot recover 3-D pelvis motion or individual foot loads.
        if horizontal is None:
            blockers.append("horizontal_speed_unknown")
        elif horizontal > .03:
            blockers.append("horizontal_speed_over_sim_reference")
        if self.max_spin > .08:
            blockers.append("torso_spin_over_sim_reference")
        if self.max_speed > .30:
            blockers.append("joint_speed_over_sim_reference")
        return dict(controller="U346 + F200 + settled", motor_commands_sent=0,
                    entry_fsm_id=entry_fsm_id, entry_fsm_mode=entry_fsm_mode,
                    entry_blockers=blockers, transfer_allowed=False,
                    prior_goal="measured_pose_proxy" if self.prior == "pose" else "load_equivalent_proxy",
                    peak_history_offset_rad=self.max_offset, peak_warmup_tau_est_nm=self.max_load,
                    prior_goal_verified=False, support_verified=False,
                    transition_verified=False, virtual_speed_mps=.5, diagnostic_only=True,
                    policy_cycles=self.decisions, virtual_walking_cycles=self.decisions-50,
                    observed_warmup_peak_joint_rad_s=self.max_speed,
                    observed_warmup_peak_gyro_rad_s=self.max_spin,
                    observed_warmup_peak_horizontal_m_s=horizontal,
                    hip_cycles=self.changed, ankle_samples=self.effort_samples,
                    damped_samples=self.damped, peak_brake_nm=self.peak_brake,
                    first_pose_gap_rad=self.first_gap, first_gap_joint=self.first_axis,
                    first_gap_detail=self.first_detail,
                    first_pose_to_speed_ratio=self.first_ratio, first_speed_joint=self.first_speed_axis,
                    max_target_step_rad=self.peak_step, target_joint=self.step_axis,
                    target_step_over_cycles=self.fast_steps,
                    peak_target_step_to_speed_ratio=self.peak_target_ratio,
                    peak_unclipped_pd_ratio=self.peak_torque_ratio, pd_joint=self.load_axis,
                    unclipped_pd_over_samples=self.over,
                    inference_p95_ms=float(np.percentile(self.inference, 95)),
                    inference_p99_ms=float(np.percentile(self.inference, 99)),
                    inference_max_ms=max(self.inference))


def recorded(policy, path, prior="pose"):
    return replay_recording(Shadow(policy, prior), path)


def replay_recording(shadow, path):
    policy = shadow.p
    meta = json.loads((path/"manifest.json").read_text())
    with np.load(path/"inputs.npz", allow_pickle=False) as saved:
        data = dict(saved)
    states, images = frames(meta, data, policy.normalize)
    horizontal = None
    if "speed" in data:
        speed = data["speed"]
        require(speed.shape == (len(data["q"]),) and np.isfinite(speed).all() and (speed >= 0.).all(),
                "기록의 수평 속력 오류")
        horizontal = float(speed[states[:51]].max())
    for i, image in zip(states[:100], images):
        shadow.observe(*(data[k][i] for k in ("q", "dq", "tau_est", "wxyz", "gyro")), image)
    summary = shadow.summary(entry_fsm_id=meta.get("entry_fsm_id"),
                             entry_fsm_mode=meta.get("entry_fsm_mode"), horizontal=horizontal)
    return dict(summary, source="teleop_recording", effort_sampling_hz=50)


class Depth:
    """Retain only the last few cropped USB frames and their host receipt times."""

    def __init__(self, normalize=normalized):
        self.normalize = normalize
        self.meta = {}
        self.queue = deque(maxlen=8)
        self.lock = threading.Lock()
        self.pixels = self.domain = None
        self.last = None
        self.error = None
        self.stop = threading.Event()

    def receive(self, image, stamp):
        if self.stop.is_set():
            raise InterruptedError("end of sensor preview")
        if self.pixels is None:
            self.pixels = depth_pixels(self.meta["intrinsics"], realsense._sdk())
            self.domain = stamp["device_timestamp_domain"]
        now = (stamp["host_rx_monotonic_ns"], stamp["frame_number"], stamp["device_timestamp_ms"])
        require(now[2] is not None and np.isfinite(now[2]) and self.domain == stamp["device_timestamp_domain"]
                and (self.last is None or all(i > j for i, j in zip(now, self.last))), "USB 영상 시각 오류")
        self.last = now
        z = image[self.pixels]
        require(z.shape == (18, 32) and z.dtype == np.uint16 and z.any(), "깊이 결측")
        with self.lock:
            self.queue.append((now[0], z))

    def image_at(self, now):
        require(self.error is None, self.error)
        with self.lock:
            frame = next((x for x in reversed(self.queue) if x[0] <= now-LAG_NS), None)
        if frame is None:
            return None
        at, z = frame
        require(now-at <= MAX_AGE, "USB 깊이 40 ms 초과")
        return at, self.normalize(z[None], self.meta["depth_scale_m"])[0]

    def collect(self):
        try:
            realsense.record(8., *realsense.G1_DEPTH_PROFILE, None, self.receive, self.meta)
        except InterruptedError:
            if not self.stop.is_set():
                self.error = "USB 읽기 중단"
        except Exception as exc:
            self.error = str(exc)


@contextmanager
def sensors(interface, domain, normalize=normalized):
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_
    from unitree_sdk2py.utils.crc import CRC

    crc = CRC()
    low, imu, depth = Receiver(0), Receiver(0), Depth(normalize)
    with subscribe(interface, domain, low):
        reader = ChannelSubscriber(TORSO, IMUState_)
        reader.Init(imu.on_sample, 0)
        worker = threading.Thread(target=depth.collect, daemon=True)
        try:
            worker.start()
            yield low, imu, depth, crc
        finally:
            depth.stop.set()
            reader.Close()
            if worker.is_alive():
                worker.join(timeout=1.5)
            require(not worker.is_alive(), "USB 종료 미확인")


def values(state, imu, crc):
    require(state.mode_pr == 0 and state.mode_machine == 5 and len(state.motor_state) >= 29,
            "G1 29축 PR 모드 미확인")
    require(crc.Crc(state) == state.crc, "LowState CRC 불일치")
    motors = state.motor_state[:29]
    temps = np.asarray([list(m.temperature) for m in motors], dtype=float)
    require(temps.shape == (29, 2) and np.isfinite(temps).all() and temps.max() < 80.,
            "랩 모터 온도 경보 또는 미수신")
    return (*[np.array([getattr(m, k) for m in motors], dtype=float) for k in ("q","dq","tau_est")],
            np.asarray(imu.quaternion, dtype=float), np.asarray(imu.gyroscope, dtype=float))


def monitor(policy, low, imu, depth, crc, clock=time.monotonic_ns, wait=time.sleep, *, prior="pose"):
    shadow = Shadow(policy, prior)
    start = clock()
    while True:
        require(depth.error is None, depth.error)
        if low.snapshot()[0] and imu.snapshot()[0] and depth.image_at(clock()) is not None:
            break
        require(clock()-start < 5_000_000_000, "USB·LowState·몸통 IMU 동시 수신 실패")
        wait(.005)
    origin = clock()
    previous = previous_imu = previous_frame = None
    tick_start = None
    shared_ticks = 0
    repeated_imu = repeated_frame = 0
    ages, costs, state_ages, late, repeats = [], [], [], 0, 0
    for tick in range(400):
        due = origin + tick*PERIOD_NS
        delta = due-clock()
        if delta > 0:
            wait(delta/1.e9)
        require(depth.error is None, depth.error)
        low_item, imu_item = low.snapshot()[0], imu.snapshot()[0]
        require(low_item is not None and imu_item is not None, "관절 또는 IMU 누락")
        now = clock()
        require(0 <= now-due < LAG_NS, "실시간 처리 지연 20 ms 이상")
        t, msg = low_item
        u, torso = imu_item
        require(0 <= now-t <= MAX_AGE and 0 <= now-u <= MAX_AGE, "관절 또는 IMU 수신 지연")
        # Distinct CRC-checked samples can share a firmware tick. Never refresh
        # its age until tick advances, or accept a replay with a new timestamp.
        current = (t, msg.tick, msg.crc)
        if previous is None or msg.tick > previous[1]:
            require(previous is None or t > previous[0], "LowState 시각 역전")
            tick_start = t
        elif current != previous:
            require(t > previous[0] and msg.tick == previous[1] and msg.crc != previous[2],
                    "LowState 시각 또는 tick 역전·중복")
            shared_ticks += 1
        require(now-tick_start <= MAX_AGE, "LowState tick 갱신 지연")
        state_ages.append(((now-tick_start)/1.e6, (now-u)/1.e6))
        require(previous_imu is None or u >= previous_imu, "IMU 수신 시각 역전")
        repeats += int(previous == current)
        repeated_imu += int(previous_imu == u)
        previous, previous_imu = current, u
        image = None
        if tick % 4 == 0:
            frame = depth.image_at(now)
            require(frame is not None, "지연된 깊이 프레임 없음")
            at, image = frame
            require(LAG_NS <= now-at <= MAX_AGE and (previous_frame is None or at >= previous_frame),
                    "영상 시각 또는 지연 오류")
            repeated_frame += int(previous_frame == at)
            previous_frame = at
            ages.append((now-at)/1.e6)
        shadow.observe(*values(msg, torso, crc), image)
        end = clock()
        costs.append((end-now)/1.e6)
        late += int(end > due+PERIOD_NS)
        require(end-due < LAG_NS, "단일 주기 처리 지연 20 ms 이상")
    require(depth.error is None, depth.error)
    return dict(shadow.summary(), source="PC2_USB_DDS", effort_sampling_hz=200,
                peak_frame_age_ms=max(ages), min_frame_age_ms=min(ages),
                max_lowstate_age_ms=max(a for a, b in state_ages),
                max_torso_imu_age_ms=max(b for a, b in state_ages),
                repeated_lowstate=repeats, same_tick_new_payload=shared_ticks, repeated_torso_imu=repeated_imu,
                repeated_depth=repeated_frame, missed_5ms=late, max_cycle_ms=max(costs))


def static_snapshot(interface, domain):
    # Isolate the native C++ DDS client from the Python sensor subscribers.
    helper = Path(__file__).with_name("stair_status.py")
    try:
        result = subprocess.run([sys.executable, "-B", str(helper), interface, str(domain)],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, timeout=6)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("기록용 FSM 조회 시간 초과") from exc
    require(result.returncode == 0, "기록용 FSM 조회 실패")
    state = json.loads(result.stdout)
    require(isinstance(state, list) and all(type(v) is int for v in state)
            and state == [501, 0], f"기록 중단 · FSM 501 정적 상태 미확인 {state}")
    return state


def capture_only(interface, domain):
    from unitree_sdk2py.utils.crc import CRC

    # Load the native CRC library before opening any DDS or USB device.
    crc = CRC()
    start = static_snapshot(interface, domain)
    meta, samples = stair_sensors.capture(interface, domain, crc)
    end = static_snapshot(interface, domain)
    meta.update(entry_fsm_id=start[0], entry_fsm_mode=start[1],
                end_fsm_id=end[0], end_fsm_mode=end[1])
    return stair_sensors.save(meta, samples, Path("/workspace/runs"))


def main():
    parser = argparse.ArgumentParser(description="G1 EDU · 정지 후 계단 정책 관측 전용 · 모터 발행 없음",
                                     epilog="저장 기록 성능 비교 · g1-stair --profile --state PATH")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture", action="store_true", help="정지한 FSM 501에서 센서 2초 기록만 수행")
    group.add_argument("--live", action="store_true", help="PC2 USB·DDS 약 2초 진단")
    group.add_argument("--state", type=Path, help="저장된 계단 센서 기록 폴더")
    group.add_argument("--check", action="store_true", help="모델과 ONNX 로딩만 확인")
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default=os.getenv("G1_B0_BACKEND", "cpu"),
                        help="깊이 전처리·인코더·행동 정책·피드백 연산 장치. cuda는 GPU 연산 검증 필수")
    parser.add_argument("--interface", help="실제 기체 유선 NIC")
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--prior", choices=("pose", "load"), default="pose",
                        help="정지 이력을 측정각 또는 하중을 반영한 가상 목표각으로 구성")
    args = parser.parse_args()
    if (args.live or args.capture) and (not args.interface or not 0 <= args.domain <= 232):
        parser.error("--live 또는 --capture에는 실제 --interface와 유효한 DDS domain이 필요합니다.")
    try:
        if args.capture:
            capture_only(args.interface, args.domain)
            return 0
        # The SDK may print a reader warning while closing subscriptions.
        # Keep diagnostics visible on stderr and reserve stdout for JSON.
        with redirect_stdout(sys.stderr):
            policy = B0(bundle(args.bundle), args.backend)
            check_mapping(policy)
            if args.live:
                with sensors(args.interface, args.domain, policy.normalize) as args_live:
                    report = monitor(policy, *args_live, prior=args.prior)
            elif args.state:
                report = recorded(policy, args.state, args.prior)
            else:
                report = dict(artifact=BUNDLE_SHA, policy=MODEL, joints=len(policy.sdk),
                              sdk_layout=check_sdk(policy), motor_commands_sent=0)
        report["backends"] = policy.backends
        print(json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2))
    except (OSError, RuntimeError, ValueError, AttributeError, KeyError, TypeError,
            ImportError, IndexError, tarfile.TarError) as exc:
        print(f"관측 중단 · {exc} · 모터 명령 전송 없음", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
