# Author: Codex (IIC)
"""B0 policy controller shared by the PC2 worker and transport-free diagnostics."""
import argparse
from collections import deque
from contextlib import contextmanager, redirect_stdout
import hashlib
import io
from itertools import count
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import threading
import time
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

if __package__:
    from .b0_replay import B0 as ReplayPolicy, JointLayout, frames, normalized
else:
    from b0_replay import B0 as ReplayPolicy, JointLayout, frames, normalized
from g1_teleop import stair_sensors
from g1_teleop.control import B0_ENTRY_FSM, B0_FORWARD_SPEED
from g1_teleop.stair_sensors import TORSO, depth_pixels
from g1stairs.camera import realsense
from g1stairs.monitoring.telemetry import Receiver, subscribe
from stop_balance import READY_TICKS, ankle_torque, damp_retraction, equivalent_rest_target

MODEL = "gpu1_f200b_12750"
BUNDLE = Path("/workspace/runs/gpu1_b12750_f200_u13096.tar")
BUNDLE_SHA = "c291c9c3c6547ce6464deacb0887a6256a3ad6d8b79608131fa588e1bea6ba4d"
BUNDLE_BYTES = 5335040
PERIOD_NS = 5_000_000
MOTOR_DT = PERIOD_NS / 1.e9
# Use the G1 UserCtrl example's arm motion rate while matching the first
# arm posture. This does not slow the leg or waist policy to the arm rate.
ARM_ENTRY_RAD_S = .5
LAG_NS = 20_000_000
MAX_AGE = 40_000_000
HISTORY_CYCLES = 51  # Samples at t=0 through t=1s inclusive, at 50 Hz.
# Legacy 501 measurements remain useful for offline comparisons.
DIAGNOSTIC_FSMS = (501, B0_ENTRY_FSM)

# Independent of telemetry.JOINT_NAMES. Match simulation/policy/rollout.py JOINTS
# to the SDK2 G1JointIndex (example/g1/low_level/g1_ankle_swing_example.cpp, PR).
ACTOR_TO_SDK = (15, 22, 14, 16, 23, 13, 17, 24, 12, 18, 25, 0, 6, 19, 26,
                1, 7, 20, 27, 2, 8, 21, 28, 3, 9, 4, 10, 5, 11)


class B0(ReplayPolicy):
    """One B12750 policy for the existing stair mode. Keep historical B0 replay intact."""

    model = MODEL
    hashes = {
        MODEL + "/exported/actor.onnx": "dda305555dc152ff414bc227544b6b9820f3bac2d79b3993ccdbc295f8ccc6ad",
        MODEL + "/exported/0-depth_encoder.onnx": "5eb78e8d00261287690c5935c338c22d8274ff5b7178fa5d9cc8624ba8d3f94e",
        MODEL + "/feedback.onnx": ReplayPolicy.hashes[ReplayPolicy.model + "/feedback.onnx"],
    }


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bundle(path):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size == BUNDLE_BYTES,
            "B12750 모델 묶음 경로 또는 크기 불일치")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == BUNDLE_SHA, "B12750 모델 묶음 해시 불일치")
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
    report = dict(disabled_slots=len(copy.motor_cmd), checked_joints=len(JOINT_NAMES),
                  actor_mapping_verified=True, crc_roundtrip=True, lowstate_crc_checked=True)
    try:
        import _g1_userctrl as native
    except ModuleNotFoundError as exc:
        if exc.name != "_g1_userctrl" or os.getenv("G1_B0_BACKEND") == "cuda":
            raise
        return report  # CPU diagnostic image
    # Compare the GPU image's actual packer against an independent SDK2 IDL
    # reference. Deliberately never open a channel or call write().
    fields = np.zeros((5, 29), np.float32)
    for i, m in enumerate(copy.motor_cmd[:29]):
        m.mode = 1
        fields[:, i] = m.q, m.dq, m.kp, m.kd, m.tau
    handle = native.allocate()
    native.prepare(handle, copy.mode_pr, copy.mode_machine, fields.tobytes())
    packet = native.packet(handle)
    require(int.from_bytes(packet[-4:], "little") == crc.Crc(copy), "UserCtrl SDK2 패킷 CRC 불일치")
    report.update(userctrl_mode1_joints=29, userctrl_unused_slots=6, userctrl_crc_checked=True)
    return report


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


def check_depth(image):
    require(image.shape == (18, 32) and np.isfinite(image).all()
            and 0. < image.min() <= image.max() <= 1., "깊이 입력 범위 오류")


def load_history(p, x, v, tau):
    ref = equivalent_rest_target(x, v, tau[p.sdk])
    require(np.all((ref >= p.lower) & (ref <= p.upper))
            and np.all((ref >= p.urdf[:, 0]) & (ref <= p.urdf[:, 1])),
            "하중 환산 입력 범위 이탈")
    previous = np.empty(29)
    previous[p.sdk] = ref
    return previous


def virtual_pd(p, x, v, goal):
    extra = ankle_torque(x[25:], v[25:], p.lower[25:], p.upper[25:])
    require(np.isfinite(extra).all() and np.all(extra*v[25:] <= 1.e-8)
            and abs(extra).max() <= 15., "가상 발목 감쇠 오류")
    torque = p.kp*(goal-x)-p.kd*v
    torque[25:] += extra
    ratio = np.abs(torque)/p.effort
    require(np.isfinite(ratio).all(), "가상 PD 계산 오류")
    return extra, ratio


class Shadow:
    """Warm history for one second, then evaluate a virtual forward request."""

    def __init__(self, policy, prior="pose", speed=.50):
        self.p = policy
        self.speed = speed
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
            check_depth(image)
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
                    previous = load_history(p, x, v, tau)
                    self.max_offset = max(self.max_offset, float(np.abs(previous-q).max()))
            target = p.step(q, dq, quat, gyro, image, self.first,
                            self.speed if t >= 50 else 0., max(0., (t-50)*.02),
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
        extra, ratio = virtual_pd(p, x, v, self.goal)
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
        if entry_fsm_id != B0_ENTRY_FSM:
            blockers.append("fsm_id_unknown" if entry_fsm_id is None else f"fsm_id_not_{B0_ENTRY_FSM}")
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
                    transition_verified=False, virtual_speed_mps=self.speed, diagnostic_only=True,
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
    return replay_recording(Shadow(policy, prior), path, teleop=True)


def replay_recording(shadow, path, *, teleop=False):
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
    fsm = tuple(meta.get(k) for k in ("entry_fsm_id", "entry_fsm_mode", "end_fsm_id", "end_fsm_mode"))
    replay = (teleop and all(type(v) is int for v in fsm) and fsm[:2] == fsm[2:]
              and fsm[0] in DIAGNOSTIC_FSMS and fsm[1] == 0)
    try:
        for i, image in zip(states[:100], images):
            shadow.observe(*(data[k][i] for k in ("q", "dq", "tau_est", "wxyz", "gyro")), image)
    except ValueError as error:
        if not replay:
            raise
        # A rejected 0.50 m/s reference must not hide the teleop result.
        trial = replay_entry(policy, data, states, images)
        raise ValueError(f"0.50 m/s 비교 실패 · {error} · teleop {json.dumps(trial, ensure_ascii=False)}") from error
    summary = shadow.summary(entry_fsm_id=meta.get("entry_fsm_id"),
                             entry_fsm_mode=meta.get("entry_fsm_mode"), horizontal=horizontal)
    if teleop:
        if replay:
            summary["teleop"] = replay_entry(policy, data, states, images)
        else:
            summary["teleop"] = {"skipped": f"기록 전후 동일 FSM(501 또는 {B0_ENTRY_FSM}) 정지 확인 없음"}
    return dict(summary, source="teleop_recording", effort_sampling_hz=50)


def replay_entry(policy, data, states, images):
    """Run the real controller on recorded input only. No DDS, transfer or output."""
    ctrl = StairController(policy)
    report = dict(forward_mps=B0_FORWARD_SPEED, motor_commands_sent=0)
    # Fill one second of history, then emulate ownership and a fresh i.
    # Between 50 Hz samples reuse the recorded state, not an invented response.
    for tick, (i, image) in enumerate(zip(states[:HISTORY_CYCLES+2], images)):
        stage = "prepare" if tick < HISTORY_CYCLES else "hold" if tick == HISTORY_CYCLES else "forward"
        sample = [data[k][i] for k in ("q", "dq", "tau_est", "wxyz", "gyro")]
        command = "forward" if stage == "forward" else "hold"
        for sub in range(1 if stage == "prepare" else 4):
            try:
                frame = ctrl.observe(*sample, image if sub == 0 else None, command,
                                     owned=stage != "prepare", speed=B0_FORWARD_SPEED)
            except ValueError as error:
                return dict(report, stopped_at=stage, reason=str(error))
            if stage == "prepare" and ctrl.prepared:
                report[stage] = dict(policy_cycles=ctrl.decisions, motor_target=frame is not None)
            if ctrl.rejected_forward:
                return dict(report, stopped_at=stage, reason=ctrl.rejected_forward)
            if frame is not None:
                ctrl.accept(frame, command, decision=sub == 0)
                if sub == 0:
                    requested = np.abs(ctrl.destination-sample[0][policy.sdk])
                    report[stage] = dict(requested_travel_ratio=float((requested/(.02*policy.speed)).max()))
        if frame is not None:
            gap = np.abs(frame.q-sample[0])[policy.sdk]
            j = int(gap.argmax())
            report[stage].update(max_gap_rad=float(gap[j]), sdk_index=int(policy.sdk[j]),
                                 joint=policy.names[j], max_travel_ratio=float((gap/(.02*policy.speed)).max()))
    return report


def replay_standing(policy, path):
    """Compare the legacy measured-angle hold with zero-speed B0.

    No live inputs, command transport or simulated state updates. The frozen
    depth condition is an offline sensitivity test, never a motor fallback.
    """
    meta = json.loads((path/"manifest.json").read_text())
    with np.load(path/"inputs.npz", allow_pickle=False) as saved:
        data = dict(saved)
    states, images = frames(meta, data, policy.normalize)
    samples = [tuple(data[k][i] for k in ("q", "dq", "tau_est", "wxyz", "gyro"))
               for i in states[:100]]
    check_mapping(policy)
    start = HISTORY_CYCLES
    require(len(samples) > start, "정지 이력 이후 표본 부족")
    # This historical baseline is deliberately independent of the live controller.
    legacy_hold = samples[start][0].copy()

    def predict(frozen):
        policy.reset()
        outputs = []
        for tick, (q, dq, tau, quat, gyro) in enumerate(samples):
            measured(policy, q, dq, tau, quat, gyro)
            require(abs(dq).max() <= .30 and np.linalg.norm(gyro) <= .08, "정지 기록 범위 이탈")
            image = images[start-1] if frozen and tick >= start else images[tick]
            check_depth(image)
            if tick <= start:
                prior = load_history(policy, q[policy.sdk], dq[policy.sdk], tau)
                first = image.mean()
            else:
                # After the hypothetical handoff feed B0 its own last action.
                prior = None
            target = policy.step(q, dq, quat, gyro, image, first, 0., 0., previous_goal=prior)
            if tick >= start:
                outputs.append(target.copy())
        return np.asarray(outputs)

    fresh, frozen = predict(False), predict(True)
    sdk = policy.sdk
    legs = sdk < 12
    first_gap = abs(fresh[0] - legacy_hold[sdk])
    diff = abs(fresh - frozen)
    return dict(source="recorded_zero_speed", motor_commands_sent=0, transfer_allowed=False,
                balance_verified=False, entry_fsm_id=meta.get("entry_fsm_id"),
                end_fsm_id=meta.get("end_fsm_id"), history_cycles=start,
                compared_cycles=len(fresh), policy_hz=50,
                hold_measured_max_rad=float(abs(legacy_hold-samples[start][0]).max()),
                first_policy_hold_max_rad=float(first_gap.max()),
                first_policy_hold_leg_max_rad=float(first_gap[legs].max()),
                first_policy_hold_max_travel_ratio=float((first_gap/(.02*policy.speed)).max()),
                frozen_depth_max_rad=float(diff.max()),
                frozen_depth_leg_max_rad=float(diff[:, legs].max()))


class MissingDepthWindow(ValueError):
    """No crop in the delayed input window. Stream health is checked separately."""


class Depth:
    """Retain only the last few cropped USB frames and their host receipt times."""

    def __init__(self, normalize=normalized):
        self.normalize = normalize
        self.meta = {}
        self.queue = deque(maxlen=8)
        self.lock = threading.Lock()
        self.pixels = self.domain = None
        self.received = self.last = None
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
                and (self.received is None or all(i > j for i, j in zip(now, self.received))), "USB 영상 시각 오류")
        self.received = now
        z = image[self.pixels]
        require(z.shape == (18, 32) and z.dtype == np.uint16, "깊이 형식 오류")
        # A missing crop cannot refresh the valid depth stream. An earlier
        # real frame is eligible only within the original lag and age limits.
        if not z.any():
            return
        with self.lock:
            self.queue.append((now[0], z))
            self.last = now

    def image_at(self, now, *, diagnostic=False):
        require(self.error is None, self.error)
        with self.lock:
            frame = next((x for x in reversed(self.queue) if x[0] <= now-LAG_NS), None)
            # Match b0_replay.frames at startup, before a full policy period exists.
            if diagnostic and frame is None and self.queue and self.queue[0][0] <= now:
                frame = self.queue[0]
        if frame is None:
            return None
        at, z = frame
        if not diagnostic and now-at > MAX_AGE:
            raise MissingDepthWindow("USB 깊이 40 ms 초과")
        return at, self.normalize(z[None], self.meta["depth_scale_m"])[0]

    def check_stream(self, now):
        # Policy input is deliberately delayed by 20 ms and held over four
        # 5 ms PD ticks. Check the age of the stream independently of that lag.
        require(self.last is not None and now-self.last[0] <= MAX_AGE, "USB 깊이 수신 중단")

    def collect(self, continuous=False):
        try:
            realsense.record(None if continuous else 8., *realsense.G1_DEPTH_PROFILE,
                             None, self.receive, self.meta)
            if continuous and not self.stop.is_set():
                self.error = "USB 깊이 스트림 종료"
        except InterruptedError:
            if not self.stop.is_set():
                self.error = "USB 읽기 중단"
        except Exception as exc:
            self.error = str(exc)


@contextmanager
def depth_stream(normalize, continuous):
    depth = Depth(normalize)
    worker = threading.Thread(target=depth.collect, args=(continuous,), daemon=True)
    worker.start()
    try:
        yield depth
    finally:
        depth.stop.set()
        worker.join(timeout=1.5)
        require(not worker.is_alive(), "USB 종료 미확인")


@contextmanager
def sensors(interface, domain, normalize=normalized, *, continuous=False):
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_
    from unitree_sdk2py.utils.crc import CRC

    # The first SDK import can exceed the 40 ms depth age limit. Load it
    # before subscribing, including when another process owns the camera.
    realsense._sdk()
    crc = CRC()
    low, imu = Receiver(0), Receiver(0)
    with subscribe(interface, domain, low):
        reader = ChannelSubscriber(TORSO, IMUState_)
        reader.Init(imu.on_sample, 0)
        try:
            with depth_stream(normalize, continuous) as depth:
                yield low, imu, depth, crc
        finally:
            reader.Close()


def live_monitor(policy, interface, domain, prior, reader="auto"):
    """Keep high-frequency DDS callbacks off the diagnostic inference thread."""
    observer = None
    if reader == "auto":
        try:
            import _g1_observe as observer
        except ModuleNotFoundError as error:
            if error.name != "_g1_observe":
                raise
    shadow = Shadow(policy, prior, speed=B0_FORWARD_SPEED)
    if observer is None:
        with sensors(interface, domain, policy.normalize) as sources:
            depth = sources[2]
            report = _loop(shadow, *sources, time.monotonic_ns, time.sleep)
    else:
        realsense._sdk()
        handle = observer.subscribe(domain, interface)
        try:
            with depth_stream(policy.normalize, False) as depth:
                report = _loop(shadow, None, None, depth, None, time.monotonic_ns,
                               time.sleep, read_pair=lambda: observer.snapshot(handle))
        finally:
            del handle
    return dict(report, state_reader="sdk2_cpp" if observer else "sdk2_python",
                depth_source=depth.meta.get("depth_source", "usb_z16"),
                depth_scale_m=depth.meta["depth_scale_m"], intrinsics=depth.meta["intrinsics"])


def unpack_observation(payload):
    """The native reader has checked HG CRC, mode, temperatures and finite values."""
    data = np.frombuffer(payload, dtype=np.float32)
    require(data.size == 94, "SDK2 관절·IMU 배열 크기 오류")
    data = data.astype(float)
    return data[:29], data[29:58], data[58:87], data[87:91], data[91:]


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


class JointFrame(NamedTuple):
    """One candidate in SDK slot order. No DDS publisher or motor-enable flags."""
    q: np.ndarray
    dq: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau: np.ndarray


class TargetLimit(ValueError):
    """A candidate joint command exceeded a motor limit."""


class StairController:
    """One B0 history for zero-speed and forward commands, at 50 Hz."""

    def __init__(self, policy):
        check_mapping(policy)
        if hasattr(policy, "reset"):
            policy.reset()
        self.p = policy
        self.decisions = 0
        self.forward_steps = 0
        self.first = self.goal = None
        self.peak_pd = 0.
        self.order = np.argsort(policy.sdk)
        self.preview = None
        self.destination = self.pending = None
        self.matching_arm = policy.sdk >= 15
        self.entry_rate = np.minimum(policy.speed, ARM_ENTRY_RAD_S)
        self.rejected_forward = None
        self.stationary = 0
        self.can_return = False

    @property
    def prepared(self):
        return self.preview is not None

    def limit(self, ratio, label, error=TargetLimit):
        j = int(np.argmax(ratio))
        if not np.isfinite(ratio[j]) or ratio[j] > 1.:
            raise error(f"{label} · {self.p.names[j]} · {ratio[j]:.3f}배")

    def observe(self, q, dq, tau, quat, gyro, image, command, *, owned, speed, dt=MOTOR_DT):
        sample = q, dq, tau, quat, gyro
        x, v, forward = self.sense(sample, command, owned)
        target = None
        if image is not None:
            target = self.predict(sample, image, forward, speed)
        return self.render(x, v, forward, owned, target, dt)

    def sense(self, sample, command, owned):
        q, dq, tau, quat, gyro = sample
        p = self.p
        self.rejected_forward = None
        measured(p, q, dq, tau, quat, gyro)
        x, v = q[p.sdk], dq[p.sdk]
        forward = command == "forward"
        require(not owned or self.prepared, "정지 정책 준비 전 인계")
        require(not forward or (owned and self.goal is not None), "B0 첫 정지 목표 송신 전 이동 입력")
        stationary = abs(v).max() <= .30 and np.linalg.norm(gyro) <= .08
        if not owned:
            self.limit(abs(v)/.30, "정지 중 관절 속도 초과", ValueError)
            if not stationary:
                raise ValueError("정지 중 몸통 각속도 초과")
        elif forward and not self.forward_steps and not stationary:
            # A matching arm can still be moving at the first key press.
            # Reject that input without terminating the zero-speed controller.
            self.rejected_forward = "정지 상태 미확인"
            forward = False
        self.stationary = self.stationary + 1 if owned and stationary and not forward else 0
        self.can_return = self.stationary >= READY_TICKS
        return x, v, forward

    def inputs(self, sample, forward, speed):
        q, dq, tau, quat, gyro = sample
        p = self.p
        # Only previously written targets may enter the observation history.
        previous = (load_history(p, q[p.sdk], dq[p.sdk], tau)
                    if self.goal is None else self.goal[self.order])
        return (q, dq, quat, gyro, previous, speed if forward else 0.,
                self.forward_steps*.02 if forward else 0.)

    def predict(self, sample, image, forward, speed):
        check_depth(image)
        q, dq, quat, gyro, previous, velocity, age = self.inputs(sample, forward, speed)
        if age == 0:
            self.first = image.mean()
        return self.p.step(q, dq, quat, gyro, image, self.first, velocity, age, previous_goal=previous)

    def render(self, x, v, forward, owned, target, dt):
        if target is None:
            if not owned:
                return None
            require(forward or not self.forward_steps, "전진 종료 시 속도 0 추론 필요")
            # A lease can arrive between policy ticks. Revalidate the most
            # recent zero-speed prediction against the current joint sample.
            return self._frame(x, v, self.preview if self.goal is None else self.destination, dt)

        self.decisions += 1
        if not owned:
            if self.decisions >= HISTORY_CYCLES:
                self._validate(x, v, target)
                self.preview = target.copy()
            return None
        if not forward:
            return self._frame(x, v, target, dt)
        try:
            return self._frame(x, v, damp_retraction(target, x, v), dt)
        except TargetLimit as error:
            # Only an unstarted step can reuse the preceding zero-speed
            # policy target for this interval. Its PD check still applies.
            if self.forward_steps:
                raise
            self.rejected_forward = str(error)
            return self._frame(x, v, self.destination, dt)

    def accept(self, frame, command, *, decision):
        """Commit only a written target, or the equivalent step in replay."""
        self.goal = frame.q[self.p.sdk]
        self.destination = self.pending
        self.matching_arm &= self.goal != self.destination
        if command != "forward":
            self.forward_steps = 0
        elif decision:
            self.forward_steps += 1

    def _validate(self, x, v, goal, stage="정책 목표"):
        p = self.p
        bad = (~np.isfinite(goal) | (goal < p.lower) | (goal > p.upper)
               | (goal < p.urdf[:, 0]) | (goal > p.urdf[:, 1]))
        if bad.any():
            raise TargetLimit(f"목표각 범위 이탈 · {p.names[int(bad.argmax())]}")
        extra, ratio = virtual_pd(p, x, v, goal)
        self.limit(ratio, stage + " 가상 PD 토크 상한 초과")
        self.peak_pd = max(self.peak_pd, float(ratio.max()))
        return extra

    def _frame(self, x, v, target, dt):
        p = self.p
        # A policy destination may span many motor periods. Consume one
        # increment per write, starting from the latest measured pose. Never
        # advance while preparing, on a skipped write or for a missed period.
        require(0. <= dt <= MOTOR_DT, "모터 주기 오류")
        origin = x if self.goal is None else self.goal
        delta = np.where(self.matching_arm, self.entry_rate, p.speed) * dt
        goal = np.clip(target, origin-delta, origin+delta)
        extra = self._validate(x, v, target)
        if not np.array_equal(goal, target):
            extra = self._validate(x, v, goal, "속도 제한 후 송신 후보")
        self.pending = target
        ff = np.zeros(29)
        ff[p.sdk[25:]] = extra
        return JointFrame(goal[self.order], np.zeros(29), p.kp[self.order], p.kd[self.order], ff)


class PolicyClock:
    """Sample at 50 Hz without making the 200 Hz loop wait on inference."""

    def __init__(self, predictor, trace=None):
        self.predictor = predictor
        self.trace = trace
        self.due = 0
        self.pending = None
        self.last_depth = None
        self.goal_at = None
        self.skipped = 0
        self.retry = None

    def step(self, ctrl, sample, depth, now, due, forward, speed):
        intent = speed if forward else 0.
        if self.retry is not None:
            target, requested, previous = self.retry
            self.retry = None
            if previous == intent and now-requested < MAX_AGE:
                return target, requested
        # A decision for a different input cannot start a step or cancel a stop.
        if self.pending is not None:
            requested, previous = self.pending
            if previous != intent:
                self.pending = requested, None
            target = self.predictor.poll()
            if target is None:
                require(not ctrl.prepared or now-requested <= MAX_AGE, "B0 추론 응답 40 ms 초과")
                return None, None
            _, valid = self.pending
            self.pending = None
            eligible = valid is not None and now-requested < MAX_AGE
            if self.trace is not None:
                self.trace.replied(now, target[ctrl.order], eligible)
            if eligible:
                return target, requested
            self.due = 0
            self.skipped += 1

        if due < self.due and (forward or not ctrl.forward_steps):
            return None, None
        try:
            frame = depth.image_at(now)
        except MissingDepthWindow:
            # One dropped 60 Hz frame can leave a hole in the 20–40 ms
            # window even when a newer crop has arrived. Never pad with zeros.
            depth.check_stream(now)
            self.skipped += 1
            return None, None
        require(frame is not None, "지연된 깊이 프레임 없음")
        stamp, image = frame
        require(LAG_NS <= now-stamp <= MAX_AGE and (self.last_depth is None or stamp >= self.last_depth),
                "영상 시각 오류 또는 영상 수신 지연")
        self.last_depth = stamp
        self.due = due + LAG_NS
        if self.predictor is None:
            # Synchronous replay for deterministic input/output comparisons.
            return ctrl.predict(sample, image, forward, speed), now
        inputs = ctrl.inputs(sample, forward, speed)
        scale = depth.meta["depth_scale_m"]
        self.predictor.submit(*inputs, image, scale)
        if self.trace is not None:
            self.trace.submitted(stamp, inputs, image, scale)
        self.pending = now, intent
        return None, None


class LateFrame(Exception):
    """Discard one unissued frame and take a new snapshot."""


def run_stairs(policy, low, imu, depth, crc, link, clock=time.monotonic_ns, wait=time.sleep,
               *, predictor=None, read_motor=None, trace=None):
    """Run the motor loop. Only production uses the native paired reader and CUDA child."""
    ctrl = StairController(policy)
    schedule = PolicyClock(predictor, trace)
    return _loop(ctrl, low, imu, depth, crc, clock, wait, link, schedule=schedule,
                 read_motor=read_motor, trace=trace)


def monitor(policy, low, imu, depth, crc, clock=time.monotonic_ns, wait=time.sleep, *, prior="pose"):
    return _loop(Shadow(policy, prior), low, imu, depth, crc, clock, wait)


def _loop(shadow, low, imu, depth, crc, clock, wait, link=None, *, read_pair=None,
          schedule=None, read_motor=None, trace=None):
    ready, last = False, None
    diagnostic = link is None
    step = getattr(link, "step", None)
    require(diagnostic or read_pair is None, "진단 전용 수신기는 모터 제어에 사용할 수 없음")
    reader = read_pair if diagnostic else read_motor
    start = clock()
    while True:
        if link is not None:
            command = link.command()
            if command == "stop":
                return None
            require(command == "hold", "준비 전 이동 입력")
        require(depth.error is None, depth.error)
        received = (reader() is not None if reader is not None
                    else low.snapshot()[0] and imu.snapshot()[0])
        if received and depth.image_at(clock(), diagnostic=diagnostic) is not None:
            break
        require(clock()-start < 5_000_000_000, "USB·LowState·몸통 IMU 동시 수신 실패")
        wait(.005)
    origin = clock()
    previous = previous_imu = previous_frame = None
    tick_start = None
    shared_ticks = 0
    repeated_imu = repeated_frame = 0
    ages, costs, state_ages = (deque(maxlen=400) for _ in range(3))
    late = repeats = 0
    overruns = 0
    max_elapsed = max_depth = max_policy = max_state = max_wake = 0
    progress_due = origin + 1_000_000_000
    owned_since = None
    last_accepted_at = None
    for tick in (range(400) if link is None else count()):
        due = origin + tick*PERIOD_NS
        delta = due-clock()
        if delta > 0 and wait(delta/1.e9) and not diagnostic:
            # The first lease or a replacement zero-speed prediction arrived
            # during the regular sleep. Start a fresh period immediately.
            wake = clock()
            if wake < due:
                origin -= due-wake
                due = wake
        if link is not None:
            command = link.command()
            if command == "stop":
                return last
            require(command == "hold" or (ready and command == "forward"), "준비 전 또는 잘못된 이동 입력")
        require(depth.error is None, depth.error)
        started = clock()
        if not diagnostic:
            if link.owned and owned_since is None:
                owned_since = started
            if started-due >= PERIOD_NS:
                # Never run a burst of catch-up writes after a late wake.
                overruns += int(started-due >= LAG_NS)
                origin += started-due
                due = started
        if reader is None:
            low_item, imu_item = low.snapshot()[0], imu.snapshot()[0]
            require(low_item is not None and imu_item is not None, "관절 또는 IMU 누락")
            t, msg = low_item
            u, torso = imu_item
            current = (t, msg.tick, msg.crc)
        else:
            pair = reader()
            require(pair is not None, "관절 또는 IMU 누락")
            t, u, seq, checksum, payload = pair[:5]
            if read_motor is not None:
                msg = SimpleNamespace(mode_pr=pair[5], mode_machine=pair[6], modes=pair[7],
                                      motorstate=pair[8], tick=seq)
            current = (t, seq, checksum)
        now = clock()
        require(now >= max(due, t, u), "처리 또는 센서 시각 역전")
        if not diagnostic:
            if link.owned:
                require(now-(last_accepted_at or owned_since) <= MAX_AGE, "모터 갱신 40 ms 초과")
            require(now-t <= MAX_AGE and now-u <= MAX_AGE, "관절 또는 IMU 수신 지연")
        # Distinct CRC-checked samples can share a firmware tick. Never refresh
        # its age until tick advances, or accept a replay with a new timestamp.
        if previous is None or current[1] > previous[1]:
            require(previous is None or t > previous[0], "LowState 시각 역전")
            tick_start = t
        elif current != previous:
            require(t > previous[0] and current[1] == previous[1] and current[2] != previous[2],
                    "LowState 시각 또는 tick 역전·중복")
            shared_ticks += 1
        if not diagnostic:
            require(now-tick_start <= MAX_AGE, "LowState tick 갱신 지연")
        state_ages.append(((now-tick_start)/1.e6, (now-u)/1.e6))
        require(previous_imu is None or u >= previous_imu, "IMU 수신 시각 역전")
        repeats += int(previous == current)
        repeated_imu += int(previous_imu == u)
        previous, previous_imu = current, u
        image = None
        if diagnostic and tick % 4 == 0:
            frame = depth.image_at(due, diagnostic=True)
            require(frame is not None, "지연된 깊이 프레임 없음")
            at, image = frame
            min_age = 0 if tick == 0 else LAG_NS
            require(due-at >= min_age and (previous_frame is None or at >= previous_frame),
                    "영상 시각 오류")
            repeated_frame += int(previous_frame == at)
            previous_frame = at
            ages.append((now-at)/1.e6)
        after_depth = clock()
        sample = unpack_observation(payload) if reader is not None else values(msg, torso, crc)
        before_policy = clock()
        if link is None:
            shadow.observe(*sample, image)
        else:
            dt = MOTOR_DT if last_accepted_at is None else min(PERIOD_NS, now-last_accepted_at)/1.e9
            if trace is not None:
                trace.sample(now, t, u, msg, sample, link.owned)
                trace.current.update(command=command, speed_m_s=link.speed if command == "forward" else 0.)
                if step is not None:
                    trace.current["step_phase"] = step.phase
            x, v, forward = shadow.sense(sample, command, link.owned)
            if step is not None and link.started and not shadow.rejected_forward:
                if not link.observe_step(t, sample, shadow.can_return):
                    forward, command = False, "hold"
                if trace is not None:
                    trace.current.update(command=command, speed_m_s=link.speed if forward else 0.,
                                         step_phase=step.phase)
            target, target_at = schedule.step(shadow, sample, depth, now, due, forward, link.speed)
            expired = schedule.goal_at is not None and now-schedule.goal_at >= MAX_AGE
            if target is None and (expired or (not forward and shadow.forward_steps)):
                # A stop invalidates forward output immediately. Wait for a new
                # zero-speed result without relabelling the last walking goal.
                candidate = None
            else:
                if trace is not None and link.owned:
                    trace.current["candidate_ns"] = target_at if target_at is not None else schedule.goal_at
                    trace.current["slew_ns"] = round(dt * 1.e9)
                candidate = shadow.render(x, v, forward, link.owned, target, dt)
            if shadow.rejected_forward:
                if trace is not None:
                    trace.current["rejected_forward"] = shadow.rejected_forward
                link.reject_forward(shadow.rejected_forward)
                command, target_at = "hold", None
                schedule.due = 0
            if not link.owned and shadow.prepared and target_at is not None:
                schedule.goal_at = target_at
        end = clock()
        costs.append((end-started)/1.e6)
        late += int(end > due+PERIOD_NS)
        overruns += int(end-due >= LAG_NS)
        if diagnostic:
            max_elapsed = max(max_elapsed, end-due)
            max_wake = max(max_wake, started-due)
            max_state = max(max_state, now-started + before_policy-after_depth)
            max_depth = max(max_depth, after_depth-now)
            max_policy = max(max_policy, end-before_policy)
        if link is not None:
            if not link.owned and end-due >= LAG_NS:
                origin += end-due
            require(depth.error is None, depth.error)
            if candidate is not None:
                def check_time():
                    finished = clock()
                    require(depth.error is None, depth.error)
                    if finished-due >= LAG_NS:
                        raise LateFrame()
                    require(finished-min(tick_start, u) <= MAX_AGE, "송신 전 센서 수신 지연")
                    depth.check_stream(finished)
                    source = target_at if target_at is not None else schedule.goal_at
                    if source is None or finished-source > MAX_AGE:
                        raise LateFrame()
                    if trace is not None:
                        trace.source = source

                try:
                    sent = link.stage(candidate, msg, command, shadow, check_time)
                except LateFrame:
                    # Do not terminate the writer for one delayed packet. Restart
                    # immediately from fresh sensors, with no skipped slew steps.
                    schedule.skipped += 1
                    schedule.due = 0
                    if target_at is not None:
                        schedule.retry = (target, target_at, link.speed if forward else 0.)
                    origin = clock()-(tick+1)*PERIOD_NS
                    continue
                if sent:
                    last_accepted_at = clock()
                    shadow.accept(candidate, command, decision=target_at is not None)
                    if target_at is not None:
                        schedule.goal_at = target_at
                    last = candidate
                else:
                    schedule.due = 0
            if (shadow.prepared and not link.owned and read_motor is not None
                    and not link.released and target_at is not None):
                # Exercise native packing and match discovery before the
                # operator can transfer control. No write, no slew advance.
                preview = shadow._frame(x, v, shadow.preview, MOTOR_DT)
                link.output.prepare(preview, msg)
                depth.check_stream(clock())
                link.output.check_reader()
                link.send(f"preview {schedule.goal_at+MAX_AGE}")
            if shadow.prepared and not link.owned and not ready:
                link.ready()
                ready = True
            if ready and end >= progress_due:
                phase = "정책 선택 · 모터 송신 없음"
                if link.owned:
                    phase = "전진" if command == "forward" else "속도 0"
                if overruns:
                    phase += f" · 20 ms 이상 지연 {overruns}회"
                if schedule.skipped:
                    phase += f" · 지연·취소 폐기 {schedule.skipped}회"
                link.progress(phase, shadow.decisions, shadow.peak_pd)
                progress_due = end + 1_000_000_000
    require(depth.error is None, depth.error)
    stale_depth = sum(age > MAX_AGE/1.e6 for age in ages)
    stale_state = sum(max(pair) > MAX_AGE/1.e6 for pair in state_ages)
    return dict(shadow.summary(), source="PC2_USB_DDS", effort_sampling_hz=200,
                cycles_at_least_20ms=overruns, depth_over_40ms=stale_depth,
                state_over_40ms=stale_state, max_due_to_finish_ms=max_elapsed/1.e6,
                max_wake_delay_ms=max_wake/1.e6, max_state_processing_ms=max_state/1.e6,
                max_depth_processing_ms=max_depth/1.e6, max_policy_processing_ms=max_policy/1.e6,
                peak_frame_age_ms=max(ages), min_frame_age_ms=min(ages),
                max_lowstate_age_ms=max(a for a, b in state_ages),
                max_torso_imu_age_ms=max(b for a, b in state_ages),
                repeated_lowstate=repeats, same_tick_new_payload=shared_ticks, repeated_torso_imu=repeated_imu,
                repeated_depth=repeated_frame, missed_5ms=late, max_cycle_ms=max(costs))


def static_snapshot(interface, domain, *, allowed_fsms):
    # Isolate the native C++ DDS client from the Python sensor subscribers.
    helper = Path(__file__).with_name("stair_status.py")
    try:
        result = subprocess.run([sys.executable, "-B", str(helper), interface, str(domain)],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, timeout=6)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("정지 상태 FSM 조회 시간 초과") from exc
    require(result.returncode == 0, "정지 상태 FSM 조회 실패")
    state = json.loads(result.stdout)
    require(isinstance(state, list) and len(state) == 2 and all(type(v) is int for v in state)
            and state[0] in allowed_fsms and state[1] == 0,
            f"FSM {' 또는 '.join(map(str, allowed_fsms))} 정적 상태 미확인 {state}")
    return state


def capture_only(interface, domain):
    from unitree_sdk2py.utils.crc import CRC

    # Load the native CRC library before opening any DDS or USB device.
    crc = CRC()
    start = static_snapshot(interface, domain, allowed_fsms=DIAGNOSTIC_FSMS)
    meta, samples = stair_sensors.capture(interface, domain, crc)
    end = static_snapshot(interface, domain, allowed_fsms=(start[0],))
    meta.update(entry_fsm_id=start[0], entry_fsm_mode=start[1],
                end_fsm_id=end[0], end_fsm_mode=end[1])
    return stair_sensors.save(meta, samples, Path("/workspace/runs"))


def main():
    parser = argparse.ArgumentParser(description="G1 EDU · 정지 후 계단 정책 관측 전용 · 모터 발행 없음",
                                     epilog="저장 기록 성능 비교 · g1-stair --profile --state PATH")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture", action="store_true",
                       help=f"정지한 FSM 501 또는 {B0_ENTRY_FSM}에서 센서 2초 기록만 수행")
    group.add_argument("--live", action="store_true", help="PC2 USB·DDS 약 2초 진단")
    group.add_argument("--state", type=Path, help="저장된 계단 센서 기록 폴더 또는 인계 기록 policy.npz")
    group.add_argument("--handoff", nargs="?", const="latest", metavar="DIR",
                       help="가장 최근 또는 지정 폴더의 B0 인계 시각과 무릎·발목 토크 기록 조회")
    group.add_argument("--standing-state", type=Path,
                       help="저장 기록으로 정지 중 B0 출력과 구버전의 측정각 고정, 깊이 갱신 중단을 비교")
    group.add_argument("--check", action="store_true", help="모델과 ONNX 로딩만 확인")
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default=os.getenv("G1_B0_BACKEND", "cpu"),
                        help="깊이 전처리·인코더·행동 정책·피드백 연산 장치. cuda는 GPU 연산 검증 필수")
    parser.add_argument("--interface", help="실제 기체 유선 NIC")
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--reader", choices=("auto", "python"), default="auto",
                        help="--live 진단 수신기 · python은 Python SDK2 수신기")
    parser.add_argument("--prior", choices=("pose", "load"),
                        help="정지 이력을 측정각 또는 하중을 반영한 가상 목표각으로 구성")
    args = parser.parse_args()
    if args.state and args.state.name == "policy.npz" and args.prior:
        parser.error("policy.npz는 저장된 직전 목표를 사용합니다.")
    if args.standing_state and args.prior:
        parser.error("--standing-state는 실기 텔레옵의 하중 이력을 사용합니다.")
    if (args.live or args.capture) and (not args.interface or not 0 <= args.domain <= 232):
        parser.error("--live 또는 --capture에는 실제 --interface와 유효한 DDS domain이 필요합니다.")
    try:
        if args.handoff is not None:
            if __package__:
                from .handoff_trace import inspect_handoff
            else:
                from handoff_trace import inspect_handoff
            print(inspect_handoff(args.handoff))
            return 0
        if args.capture:
            capture_only(args.interface, args.domain)
            return 0
        # The SDK may print a reader warning while closing subscriptions.
        # Keep diagnostics visible on stderr and reserve stdout for JSON.
        with redirect_stdout(sys.stderr):
            policy = B0(bundle(args.bundle), args.backend)
            check_mapping(policy)
            if args.live:
                report = live_monitor(policy, args.interface, args.domain, args.prior or "load", args.reader)
            elif args.state and args.state.name == "policy.npz":
                if __package__:
                    from .handoff_trace import replay_policy
                else:
                    from handoff_trace import replay_policy
                report = replay_policy(policy, args.state)
            elif args.state:
                report = recorded(policy, args.state, args.prior or "pose")
            elif args.standing_state:
                report = replay_standing(policy, args.standing_state)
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
