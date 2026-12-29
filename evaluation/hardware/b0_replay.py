# Author: Codex (IIC)
"""Read-only B0 inference on the compact USB + DDS recording. No robotics runtime."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "simulation/teleop")]
from b0_stairs import HASHES, MODEL
from g1stairs.camera.realsense import _is_g1_head_camera
from g1stairs.monitoring.telemetry import JOINT_NAMES


def checked(root, name):
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"B0 구성 불일치 · {name}")
    return data


def frames(meta, batch):
    if (not meta["complete"] or meta["joint_order"] != list(JOINT_NAMES)
            or meta["imu"] != "rt/secondary_imu" or not _is_g1_head_camera(meta["model"])):
        raise ValueError("G1 D435i·몸통 IMU·29축 순서 확인 실패")
    scale = meta["depth_scale_m"]
    t = batch["rx_ns"]
    count = len(t)
    for key, shape in dict(rx_ns=(4,), q=(29,), dq=(29,), tau_est=(29,), wxyz=(4,),
                           gyro=(3,), z16=(18, 32), frame=(), tick=(), device_ms=()).items():
        if batch[key].shape != (count, *shape) or not np.isfinite(batch[key]).all():
            raise ValueError(f"센서 배열 오류 · {key}")
    if (count < 2 or scale <= 0 or not np.isfinite(scale) or batch['z16'].dtype != np.uint16
            or t.dtype.kind != 'i' or (t < 0).any()
            or (np.ptp(t, axis=1) > 40_000_000).any() or (np.diff(t[:, :3], axis=0) <= 0).any()
            or (np.diff(t[:, 3]) < 0).any() or (np.diff(t[:, 0]) > 40_000_000).any()
            or any((np.diff(batch[k].astype(float)) <= 0).any() for k in ("frame", "tick", "device_ms"))
            or not np.allclose(np.linalg.norm(batch["wxyz"], axis=1), 1., atol=.02, rtol=0)):
        raise ValueError("측정 간격·단위·자세 또는 시계 오류")
    # A row does not exist until the last of its four signals has arrived.
    # Start the hypothetical 50 Hz clock at the first complete row.
    ready = t.max(axis=1)
    clock = np.arange(ready[0], t[-1, 0]+1, 20_000_000)
    if len(clock) < 60:
        raise ValueError("기록이 너무 짧습니다")
    state = np.searchsorted(ready, clock, side="right")-1
    # Use the first available frame to fill the initial history. Never use
    # a newer image than the latest complete row, even with a delayed IMU.
    delayed = np.searchsorted(t[:, 0], clock-20_000_000, side="right")-1
    depth = np.minimum(state, np.maximum(delayed, 0))
    z = batch['z16'][depth].astype(float)*scale
    if (z == 0).all(axis=(1, 2)).any():
        raise ValueError("깊이 전체 결측")
    z[z == 0] = 2.5
    z = np.minimum(z, 2.5)
    kernel = np.exp(-.5*np.arange(-1, 2)**2)
    for axis in (1, 2):
        pads = [(0, 0)]*3
        pads[axis] = (1, 1)
        z = np.lib.stride_tricks.sliding_window_view(np.pad(z, pads, mode="reflect"), 3, axis=axis) @ (kernel/kernel.sum())
    return state, (z/2.5).astype(np.float32)


def analyze(bundle, meta, batch):
    import onnxruntime as ort

    states, images = frames(meta, batch)
    hw = json.loads(checked(bundle, "after1/hardware.json"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1

    def graph(path):
        return ort.InferenceSession(checked(bundle, MODEL+"/"+path), opts, providers=["CPUExecutionProvider"])

    encoder, actor, feedback = map(graph, ["exported/0-depth_encoder.onnx", "exported/actor.onnx", "feedback.onnx"])
    order = np.argsort(hw["actor_indices"])
    names = [hw["order_physx"][i] for i in order]
    sdk = [JOINT_NAMES.index(n[:-6]) for n in names]
    def axis(key):
        return np.asarray(hw[key])[order]
    sign = axis("actor_to_physx_sign")
    neutral = axis("q_default_rad")*sign
    prev = np.zeros(29, dtype=np.float32)
    history = [deque(maxlen=8) for _ in range(6)]
    deltas, violations = [], []
    for step, i in enumerate(states):
        w, x, y, z = batch["wxyz"][i] / np.linalg.norm(batch["wxyz"][i])
        gravity = [2*(w*y-x*z), -2*(y*z+w*x), 2*(x*x+y*y)-1]
        joint = batch["q"][i, sdk]*sign
        dq = batch["dq"][i, sdk]*sign
        # Open-loop comparison only. The hypothetical request is never sent anywhere.
        speed = .5 if step >= 50 else 0.
        values = (batch["gyro"][i]*.25, gravity, [speed, 0., 0.], joint-neutral, dq*.05, prev)
        for hist, value in zip(history, values):
            hist.extend([np.asarray(value, np.float32)] * (1 if hist else 8))
        depth = images[np.maximum(step+np.arange(-35, 1, 5), 0)][None]
        latent = encoder.run(None, {encoder.get_inputs()[0].name: depth})[0]
        obs = np.concatenate([*(np.asarray(h).ravel() for h in history), latent.ravel()])[None]
        mean = actor.run(None, {actor.get_inputs()[0].name: obs})[0]
        context = np.array([[images[step].mean(), images[0].mean(), speed, max(0., step*.02-1)]])
        prev = feedback.run(None, dict(mean=mean, joint=joint[None], context=context))[0][0]
        target = (neutral + axis("action_scale_rad")*prev)*sign
        if not np.isfinite(target).all():
            raise ValueError("비정상 목표각")
        violations.append(((target < axis("position_lower_rad")) | (target > axis("position_upper_rad"))).any())
        deltas.append(abs(target-batch["q"][i, sdk]))
    peak = np.unravel_index(np.argmax(deltas), np.shape(deltas))
    return dict(decisions=len(states), max_target_error_rad=float(deltas[peak[0]][peak[1]]),
                joint=names[peak[1]], outside_target_ticks=int(sum(violations)), motor_commands_sent=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B0 실측 입력 오프라인 검산 · 실기 명령 없음")
    parser.add_argument("state", type=Path)
    parser.add_argument("--bundle", type=Path, default=Path.home()/"g1-local-eval/milestones/pilots"/MODEL)
    args = parser.parse_args()
    with np.load(args.state/"inputs.npz", allow_pickle=False) as data:
        report = analyze(args.bundle, json.loads((args.state/"manifest.json").read_text()), dict(data))
    print(json.dumps(report, ensure_ascii=False))
