# Author: Codex (IIC)
"""Two seconds of real G1 inputs. Subscribe only. Never import the motor client."""
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

from g1stairs.camera import realsense
from g1stairs.monitoring.telemetry import JOINT_NAMES, Receiver, subscribe
from g1stairs.session import create_part

TORSO = "rt/secondary_imu"
ODOM = "rt/odommodestate"


def depth_pixels(info, rs):
    """Project the retained 18x32 rays of the B0 optical grid into this USB stream."""
    intr = rs.intrinsics()
    intr.width, intr.height = info["width"], info["height"]
    intr.fx, intr.fy, intr.ppx, intr.ppy = (info[k] for k in ("fx", "fy", "cx", "cy"))
    model = info["distortion"].lower().split(".")[-1]
    if model not in ("none", "brown_conrady", "modified_brown_conrady"):
        raise ValueError(f"지원하지 않는 깊이 왜곡 모델 {model}")
    intr.model, intr.coeffs = getattr(rs.distortion, model), info["coefficients"]
    if not np.isfinite([intr.fx, intr.fy, intr.ppx, intr.ppy, *intr.coeffs]).all() or min(intr.fx, intr.fy) <= 0:
        raise ValueError("깊이 내부 보정값 오류")
    uv = np.array([rs.rs2_project_point_to_pixel(intr, [
        ((u+.5)/64-.5)*1.9829684971963653, ((v+.5)/36-.5)*1.1152440419261633, 1.])
        for v in range(18, 36) for u in range(16, 48)])
    if uv.shape != (576, 2) or not np.isfinite(uv).all():
        raise ValueError("깊이 투영 실패")
    x, y = np.rint(uv).astype(int).reshape(18, 32, 2).transpose(2, 0, 1)
    if x.min() < 0 or y.min() < 0 or x.max() >= intr.width or y.max() >= intr.height:
        raise ValueError("B0 시야가 카메라 영상 범위를 벗어납니다")
    return y, x


def paired_sample(received, low, torso, odom):
    """Use bounded arrival skew only. These are not hardware exposure timestamps."""
    times = [received, low[0], torso[0], odom[0]]
    if max(times)-min(times) > 40_000_000:
        return None
    msg, imu, motion = low[1], torso[1], odom[1]
    if msg.mode_pr != 0 or len(msg.motor_state) < len(JOINT_NAMES):
        raise ValueError("29축 직렬 관절 좌표(PR) 미확인")
    motors = msg.motor_state[:29]
    q, dq, tau = [[float(getattr(m, key)) for m in motors] for key in ("q", "dq", "tau_est")]
    quat, gyro = list(imu.quaternion), list(imu.gyroscope)
    speed = math.hypot(*motion.velocity[:2])
    if (len(quat) != 4 or len(gyro) != 3 or not .98 <= np.linalg.norm(quat) <= 1.02
            or not np.isfinite([*q, *dq, *tau, *quat, *gyro, speed, motion.yaw_speed]).all()):
        raise ValueError("관절·몸통 IMU·오도메트리 측정 오류")
    return dict(rx_ns=times, tick=msg.tick, q=q, dq=dq, tau_est=tau, wxyz=quat,
                gyro=gyro, speed=speed, yaw_speed=motion.yaw_speed)


def check_entry_state(msg, crc):
    # Check the original DDS payload here. Compact recordings cannot reconstruct it.
    if msg.mode_machine != 5 or msg.mode_pr != 0 or crc.Crc(msg) != msg.crc:
        raise ValueError("G1 29축 PR 또는 LowState CRC 불일치")
    temps = np.asarray([list(m.temperature) for m in msg.motor_state[:29]], dtype=float)
    if temps.shape != (29, 2) or not np.isfinite(temps).all() or temps.max() >= 80.:
        raise ValueError("랩 모터 온도 경보 또는 미수신")


def capture(interface, domain, entry=None):
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    low, torso, odom = (Receiver(capacity=0) for _ in range(3))
    meta = dict(source="G1 USB D435i + DDS", joint_order=list(JOINT_NAMES), imu=TORSO)
    if entry is not None:
        if entry != (501, 0):
            raise ValueError("기록 전 FSM 501 정적 상태 미확인")
        from unitree_sdk2py.utils.crc import CRC
        crc = CRC()
        meta.update(entry_fsm_id=entry[0], entry_fsm_mode=entry[1])
    samples, pixels = [], None
    meta["received"] = 0

    def on_frame(image, frame):
        nonlocal pixels
        meta["received"] += 1
        states = [stream.snapshot()[0] for stream in (low, torso, odom)]
        if pixels is None:
            pixels = depth_pixels(meta["intrinsics"], realsense._sdk())
        if any(s is None for s in states):
            return
        if entry is not None:
            check_entry_state(states[0][1], crc)
        sample = paired_sample(frame["host_rx_monotonic_ns"], *states)
        if sample is None:
            return
        z = image[pixels]
        if not z.any():
            return
        if samples and any(sample["rx_ns"][i] == samples[-1]["rx_ns"][i] for i in (1, 2)):
            return
        sample.update(z16=z, frame=frame["frame_number"], device_ms=frame["device_timestamp_ms"])
        if sample["device_ms"] is None:
            return
        meta["device_time_domain"] = frame["device_timestamp_domain"]
        samples.append(sample)

    with ExitStack() as stack:
        stack.enter_context(subscribe(interface, domain, low))
        for topic, typ, receiver in ((TORSO, IMUState_, torso), (ODOM, SportModeState_, odom)):
            reader = ChannelSubscriber(topic, typ)
            reader.Init(receiver.on_sample, 0)
            stack.callback(reader.Close)
        realsense.record(2., *realsense.G1_DEPTH_PROFILE, None, on_frame, meta)
    return meta, samples


def save(meta, samples, root):
    if len(samples) < 2:
        raise ValueError("USB 깊이와 LowState·secondary_imu·odommodestate 동시 수신 부족")
    batch = {key: np.asarray([s[key] for s in samples]) for key in samples[0]}
    t = batch["rx_ns"][:, 0]
    if (np.any(np.diff(t) <= 0) or np.any(np.diff(batch["frame"].astype(np.int64)) <= 0)
            or np.any(np.diff(batch["tick"].astype(np.int64)) <= 0)
            or np.any(np.diff(batch["rx_ns"][:, 1:3], axis=0) <= 0)):
        raise ValueError("카메라·관절·몸통 IMU 중복 또는 역순 수신")
    name = "stair-input-" + str(time.time_ns())
    with create_part(root, name, "state", meta) as stage:
        np.savez_compressed(stage / "inputs.npz", **batch)
    print(f"[실측] {len(t)}/{meta['received']}쌍 · {(len(t)-1)*1e9/(t[-1]-t[0]):.1f} Hz · "
          f"수평 속력 최대 {batch['speed'].max():.3f} m/s · "
          f"몸통 각속도 최대 {np.linalg.norm(batch['gyro'], axis=1).max():.3f} rad/s", flush=True)
    print(f"[실측] {root/name/'state'} · 노출 시각 동기·양발 지지·골반 기준 거리 미확인", flush=True)
    return root / name / "state"


def replay_b0(state, backend="cpu"):
    """Replay this capture only. Isolate ONNX/NumPy from both SDK processes."""
    script = Path(__file__).resolve().parents[2] / "evaluation/hardware/pc2_stairs.py"
    if not script.is_file():
        raise RuntimeError("PC2에 계단 정책 진단 코드가 없습니다. 센서 기록은 보존됩니다.")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    wheels = "/opt/g1-stair/wheels"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (wheels, "/opt/unitree_sdk2_python", env.get("PYTHONPATH"))))
    result = subprocess.run(
        [sys.executable, "-B", str(script), "--backend", backend, "--state", str(state), "--prior", "load"],
        env=env, timeout=30 if backend == "cuda" else 10,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
    if result.returncode:
        raise RuntimeError(f"B0 기록 재생 중단 (종료 코드 {result.returncode})")
    report = json.loads(result.stdout)
    if (report["backends"] != dict.fromkeys(("depth", "encoder", "actor", "feedback"), backend)
            or report["source"] != "teleop_recording" or report["diagnostic_only"] is not True
            or report["motor_commands_sent"] != 0 or report["transition_verified"] is not False
            or report["transfer_allowed"] is not False or report["support_verified"] is not False):
        raise ValueError("기록 재생 전용 결과를 확인할 수 없습니다.")
    print(f"[B0 진단] 깊이 전처리·인코더·행동 정책·피드백 {backend} · {report['policy_cycles']}회 "
          f"p95 {report['inference_p95_ms']:.2f} ms · 최대 {report['inference_max_ms']:.2f} ms\n"
          f"[B0 진단] 첫 목표와 측정각 최대 차이 "
          f"{math.degrees(report['first_pose_gap_rad']):.1f}° ({report['first_gap_joint']})\n"
          f"[B0 진단] 가상 요구 토크 최대 {report['peak_unclipped_pd_ratio']:.2f}배 "
          f"({report['pd_joint']}, 상한 초과 {report['unclipped_pd_over_samples']}회) · "
          f"목표 변화량 한계 초과 {report['target_step_over_cycles']}회\n"
          f"[B0 진단] 제어 전환 차단 · {', '.join(report['entry_blockers'])}\n"
          "[B0 진단] 기록 재생 전용 · 모터 전송 0건 · 양발 지지와 제어권 전환 미검증", flush=True)


if __name__ == "__main__":
    try:
        signal.alarm(12)
        entry = tuple(map(int, sys.argv[6:])) if sys.argv[5:6] == ["--entry-fsm"] else None
        state = save(*capture(sys.argv[1], int(sys.argv[2]), entry), Path("/workspace/runs"))
        signal.alarm(0)
    except (ImportError, OSError, ValueError, RuntimeError, AttributeError) as error:
        print(f"[센서 확인 실패] {error}", file=sys.stderr)
        sys.exit(1)
    if sys.argv[3:4] == ["--b0-shadow"]:
        try:
            replay_b0(state, sys.argv[4] if len(sys.argv) > 4 else "cpu")
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
            print(f"[B0 진단 실패] {error}", file=sys.stderr)
            sys.exit(2)
