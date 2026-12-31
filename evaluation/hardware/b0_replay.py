# Author: Codex (IIC)
"""Read-only B0 inference on the compact USB + DDS recording. No robotics runtime."""
import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "simulation/teleop")]
from b0_stairs import HASHES, MODEL
from g1stairs.camera.realsense import _is_g1_head_camera
from g1stairs.monitoring.telemetry import JOINT_NAMES


def checked(root, name, hashes=HASHES):
    data = root[name] if isinstance(root, dict) else (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != hashes[name]:
        raise ValueError(f"B0 구성 불일치 · {name}")
    return data


def frames(meta, batch, normalize=None):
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
    return state, (normalize or normalized)(batch['z16'][depth], scale)


def normalized(z16, scale):
    z = z16.astype(float)*scale
    if (z == 0).all(axis=(1, 2)).any():
        raise ValueError("깊이 전체 결측")
    z[z == 0] = 2.5
    z = np.minimum(z, 2.5)
    kernel = np.exp(-.5*np.arange(-1, 2)**2)
    for axis in (1, 2):
        pads = [(0, 0)]*3
        pads[axis] = (1, 1)
        z = np.lib.stride_tricks.sliding_window_view(np.pad(z, pads, mode="reflect"), 3, axis=axis) @ (kernel/kernel.sum())
    return (z/2.5).astype(np.float32)


class Captured:
    """One single-threaded batch-one session. Keep CUDA graph addresses stable."""

    def __init__(self, ort, data, sample, reference, name):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        provider = "CUDAExecutionProvider"
        self.session = ort.InferenceSession(data, opts, providers=[
            (provider, {"enable_cuda_graph": "1", "cudnn_conv_algo_search": "HEURISTIC"})])
        self.session.disable_fallback()
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"{name} CUDA 그래프 초기화 실패")
        self.binding = self.session.io_binding()
        self.key, value = next(iter(sample.items()))
        self.shape = value.shape
        self.source = ort.OrtValue.ortvalue_from_numpy(value, "cuda", 0)
        self.output = ort.OrtValue.ortvalue_from_shape_and_type(reference.shape, np.float32, "cuda", 0)
        self.binding.bind_ortvalue_input(self.key, self.source)
        self.binding.bind_ortvalue_output(self.session.get_outputs()[0].name, self.output)
        # Validate capture and a replay with changed input (detect stale buffers).
        if not np.array_equal(self.run(None, sample)[0], reference):
            raise RuntimeError(f"{name} CUDA 그래프 결과 불일치")

    def get_inputs(self):
        return self.session.get_inputs()

    def run(self, _, inputs):
        value = inputs[self.key]
        if value.shape != self.shape or value.dtype != np.float32 or not value.flags.c_contiguous:
            raise ValueError("CUDA 그래프 입력 형식 오류")
        self.source.update_inplace(value)
        self.session.run_with_iobinding(self.binding)
        return [self.output.numpy()]


def cuda_graph(ort, data, name, optimized=False, placement=None):
    """Require a CUDA compute node on a real warm-up run, even if ORT silently falls back."""
    provider = "CUDAExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError("CUDAExecutionProvider 없음 · Jetson GPU 이미지와 NVIDIA 런타임을 확인하세요.")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.enable_profiling = True
    with tempfile.TemporaryDirectory() as tmp:
        opts.profile_file_prefix = str(Path(tmp) / "warmup")
        session = ort.InferenceSession(data, opts, providers=[
            (provider, {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"])
        session.disable_fallback()
        if session.get_providers()[0] != provider:
            raise RuntimeError(f"{name} CUDA 초기화 실패 · CPU 자동 전환 차단")
        sample = {}
        for arg in session.get_inputs():
            shape = [1 if dim == "batch" else dim for dim in arg.shape]
            dtype = {"tensor(double)": np.float64, "tensor(float)": np.float32}[arg.type]
            sample[arg.name] = np.linspace(-.25, .25, int(np.prod(shape)), dtype=dtype).reshape(shape)
        output = session.run(None, sample)[0]
        events = json.loads(Path(session.end_profiling()).read_text())
    nodes = [e["args"] for e in events if e.get("cat") == "Node" and e.get("args", {}).get("provider")]
    ops = Counter(n.get("op_name", "") for n in nodes if n["provider"] == provider)
    cpu = Counter(n.get("op_name", "") for n in nodes if n["provider"] == "CPUExecutionProvider")
    if placement is not None:
        placement[name] = dict(cuda=dict(ops), cpu=dict(cpu))
    if optimized and name != "feedback.onnx" and cpu:
        raise RuntimeError(f"{name} CUDA 그래프에 CPU 연산 포함")
    expected = ("mul", "add", "div") if name == "feedback.onnx" else ("conv", "gemm", "matmul")
    if not any(op.lower().endswith(expected) for op in ops):
        raise RuntimeError(f"{name} CUDA 연산 실행 미확인")
    cpu_opts = ort.SessionOptions()
    cpu_opts.intra_op_num_threads = cpu_opts.inter_op_num_threads = 1
    reference = ort.InferenceSession(data, cpu_opts, providers=["CPUExecutionProvider"]).run(None, sample)[0]
    if not np.isfinite(output).all() or not np.allclose(output, reference, rtol=1e-3, atol=1e-4):
        raise RuntimeError(f"{name} CUDA 예열 결과와 CPU 기준값 불일치")
    if optimized:
        if name == "feedback.onnx":
            if __package__:
                from .cuda_feedback import CudaFeedback
            else:
                from cuda_feedback import CudaFeedback
            return CudaFeedback(data, session)
        captured = Captured(ort, data, sample, output, name)
        changed = {k: -v for k, v in sample.items()}
        if not np.array_equal(captured.run(None, changed)[0], session.run(None, changed)[0]):
            raise RuntimeError(f"{name} CUDA 그래프 재실행 불일치")
        return captured
    return session


class JointLayout:
    """Identical frozen joint maps, gains and limits on both sides of the GPU process."""

    def __init__(self, bundle):
        hw = json.loads(checked(bundle, "after1/hardware.json"))
        order = np.argsort(hw["actor_indices"])
        self.names = [hw["order_physx"][i] for i in order]
        self.sdk = np.array([JOINT_NAMES.index(n[:-6]) for n in self.names])
        if sorted(self.sdk) != list(range(29)):
            raise ValueError("29축 순서 불일치")

        def axis(key):
            return np.asarray(hw[key])[order]

        self.sign = axis("actor_to_physx_sign")
        self.neutral = axis("q_default_rad") * self.sign
        self.scale = axis("action_scale_rad")
        self.lower = axis("position_lower_rad")
        self.upper = axis("position_upper_rad")
        self.urdf = axis("position_trip_urdf_bounds_rad")
        self.speed = axis("max_speed_rad_s")
        self.effort = axis("max_motor_torque_nm")
        self.kp = axis("kp_nm_per_rad")
        self.kd = axis("kd_nm_per_rad_s")


class B0(JointLayout):
    """One frozen policy state, in training order. All external angles are in SDK order."""

    model = MODEL
    hashes = HASHES

    def __init__(self, bundle, backend="cpu", *, optimized=True):
        import onnxruntime as ort

        if backend not in ("cpu", "cuda"):
            raise ValueError("B0 backend: cpu / cuda")
        self.backends = dict.fromkeys(("depth", "encoder", "actor", "feedback"), backend)
        self.placement = {}
        super().__init__(bundle)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1

        def graph(path):
            data = checked(bundle, self.model+"/"+path, self.hashes)
            if backend == "cuda":
                return cuda_graph(ort, data, path, optimized, self.placement)
            return ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])

        self.encoder = graph("exported/0-depth_encoder.onnx")
        self.actor = graph("exported/actor.onnx")
        self.feedback = graph("feedback.onnx")
        self.normalize = normalized
        if backend == "cuda":
            if __package__:
                from .cuda_depth import CudaDepth
            else:
                from cuda_depth import CudaDepth
            self.normalize = CudaDepth(normalized, batched=optimized)
        self.reset()

    def reset(self):
        """Start an independent replay without rebuilding warmed sessions."""
        self.actor_mean = None
        self.prev = np.zeros(29, dtype=np.float32)
        self.history = [deque(maxlen=8) for _ in range(6)]
        self.images = deque(maxlen=36)

    def infer(self, body, depth, joint, context):
        latent = self.encoder.run(None, {self.encoder.get_inputs()[0].name: depth[None]})[0]
        obs = np.concatenate([body, latent.ravel()])[None]
        mean = self.actor.run(None, {self.actor.get_inputs()[0].name: obs})[0]
        self.actor_mean = mean[0]
        return self.feedback.run(None, dict(mean=mean, joint=joint[None], context=context[None]))[0][0]

    def step(self, q, dq, quat, gyro, image, first_mean, speed, age, previous_goal=None):
        w, x, y, z = quat / np.linalg.norm(quat)
        gravity = [2*(w*y-x*z), -2*(y*z+w*x), 2*(x*x+y*y)-1]
        joint = q[self.sdk] * self.sign
        if previous_goal is not None:
            self.prev = ((previous_goal[self.sdk]*self.sign-self.neutral)/self.scale).astype(np.float32)
        values = (gyro*.25, gravity, [speed, 0., 0.], joint-self.neutral,
                  dq[self.sdk]*self.sign*.05, self.prev)
        for hist, value in zip(self.history, values):
            hist.extend([np.asarray(value, np.float32)] * (1 if hist else 8))
        self.images.extend([image] * (1 if self.images else 36))
        depth = np.stack([self.images[j] for j in range(0, 36, 5)])
        body = np.concatenate([np.asarray(h).ravel() for h in self.history])
        context = np.array([image.mean(), first_mean, speed, age], dtype=np.float64)
        self.prev = self.infer(body, depth, joint, context)
        target = (self.neutral + self.scale*self.prev)*self.sign
        if target.shape != (29,) or not np.isfinite(target).all():
            raise ValueError("비정상 목표각")
        return target


def analyze(bundle, meta, batch, backend="cpu"):
    policy = B0(bundle, backend)
    states, images = frames(meta, batch, policy.normalize)
    deltas, violations = [], []
    for step, i in enumerate(states):
        # Preserve the original open-loop standing-start convention.
        target = policy.step(batch["q"][i], batch["dq"][i], batch["wxyz"][i], batch["gyro"][i],
                             images[step], images[0].mean(), .5 if step >= 50 else 0.,
                             max(0., step*.02-1))
        violations.append(((target < policy.lower) | (target > policy.upper)).any())
        deltas.append(abs(target-batch["q"][i, policy.sdk]))
    peak = np.unravel_index(np.argmax(deltas), np.shape(deltas))
    return dict(backends=policy.backends, decisions=len(states), max_target_error_rad=float(deltas[peak[0]][peak[1]]),
                joint=policy.names[peak[1]], outside_target_ticks=int(sum(violations)), motor_commands_sent=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B0 실측 입력 오프라인 검산 · 실기 명령 없음")
    parser.add_argument("state", type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--bundle", type=Path, default=Path.home()/"g1-local-eval/milestones/pilots"/MODEL)
    args = parser.parse_args()
    with np.load(args.state/"inputs.npz", allow_pickle=False) as data:
        report = analyze(args.bundle, json.loads((args.state/"manifest.json").read_text()), dict(data), args.backend)
    print(json.dumps(report, ensure_ascii=False))
