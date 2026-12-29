# Author: Codex (IIC)
"""Compare B0 backends on a saved recording with no DDS or camera access."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

if __package__:
    from . import pc2_stairs as pc
else:
    import pc2_stairs as pc


ATOL, RTOL = 1e-4, 1e-3


def stats(samples):
    p50, p95, p99 = np.percentile(samples, [50, 95, 99])
    return dict(n=len(samples), p50=p50, p95=p95, p99=p99, max=max(samples))


def replay(shadow, state):
    shadow.p.reset()
    pc.replay_recording(shadow, state)
    return shadow.inference


class Stage:
    """Time each synchronous call, then snapshot outputs before buffer reuse."""

    def __init__(self, original):
        self.original = original
        self.samples = []
        self.outputs = []

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __call__(self, *args):
        start = time.monotonic_ns()
        out = self.original(*args)
        self.samples.append((time.monotonic_ns() - start) / 1e6)
        self.outputs.append(out.copy())
        return out

    def run(self, *args):
        start = time.monotonic_ns()
        out = self.original.run(*args)
        self.samples.append((time.monotonic_ns() - start) / 1e6)
        self.outputs.append(out[0].copy())
        return out


class Trace(pc.Shadow):
    def __init__(self, policy, prior):
        super().__init__(policy, prior)
        self.goals = []

    def observe(self, *args, **kwargs):
        super().observe(*args, **kwargs)
        if self.goal is not None:
            self.goals.append(self.goal.copy())


def trace(policy, state, prior):
    shadow = Trace(policy, prior)
    stages = {name: Stage(getattr(policy, name))
              for name in ("encoder", "actor", "feedback", "normalize")}
    with ExitStack() as stack:
        for name, stage in stages.items():
            stack.enter_context(patch.object(policy, name, stage))
        replay(shadow, state)
    for name, stage in stages.items():
        expected = 1 if name == "normalize" else shadow.decisions
        pc.require(len(stage.samples) == expected, f"Incomplete {name} trace")
    pc.require(len(shadow.goals) == shadow.decisions - 50, "Incomplete goal trace")
    outputs = {name: np.stack(s.outputs) for name, s in stages.items()}
    outputs["goal_rad"] = np.stack(shadow.goals)
    timings = {name: stats(s.samples) for name, s in stages.items()}
    # Depth is normalized once for the full recording, outside Shadow.inference.
    timings["depth_batch"] = timings.pop("normalize")
    return timings, outputs


def differences(reference, candidate):
    result = {}
    for key, expected in reference.items():
        actual = candidate[key]
        pc.require(expected.shape == actual.shape, f"{key} trace shape mismatch")
        pc.require(np.isfinite(expected).all() and np.isfinite(actual).all(),
                   f"{key} non-finite trace")
        result[key] = dict(max_abs=float(np.abs(actual - expected).max()),
                           allclose=bool(np.allclose(actual, expected, atol=ATOL, rtol=RTOL)))
    return result


def benchmark(bundle, state, prior, repeats):
    policies = dict(cpu=pc.B0(bundle, "cpu"),
                    cuda_original=pc.B0(bundle, "cuda", optimized=False),
                    cuda_optimized=pc.B0(bundle, "cuda", optimized=True))
    for policy in policies.values():
        pc.check_mapping(policy)
    samples = {name: [] for name in policies}
    names = list(policies)
    # One discarded replay per backend. Rotate the starting mode across rounds.
    for i in range(repeats + 1):
        for name in names:
            elapsed = replay(pc.Shadow(policies[name], prior), state)
            if i:
                samples[name].extend(elapsed)
        names = names[1:] + names[:1]
    timings, outputs = {}, {}
    for name, policy in policies.items():
        timings[name], outputs[name] = trace(policy, state, prior)
    comparisons = {a + "_vs_" + b: differences(outputs[a], outputs[b])
                   for a, b in (("cpu", "cuda_original"), ("cpu", "cuda_optimized"),
                                ("cuda_original", "cuda_optimized"))}
    # Optimized CUDA must match original CUDA exactly, including the recurrent actions.
    exact = all(diff["max_abs"] == 0 for diff in comparisons["cuda_original_vs_cuda_optimized"].values())
    passed = exact and all(diff["allclose"] for pair in comparisons.values() for diff in pair.values())
    f200 = check_feedback(policies["cuda_original"].feedback, policies["cuda_optimized"].feedback)
    return dict(prior=prior, repeats=repeats, warmup_replays=1, motor_commands_sent=0,
                original_ort_nodes=policies["cuda_original"].placement,
                inference_ms={k: stats(v) for k, v in samples.items()},
                separate_stage_ms=timings, atol=ATOL, rtol=RTOL, comparisons=comparisons,
                exact_cuda_replay=exact, feedback_synthetic=f200,
                equivalent=passed and f200["exact"])


def check_feedback(reference, optimized):
    """Reproduce the 2048 input cases from milestones/export_residual.py."""
    rng = np.random.default_rng(927)
    n = 2048
    mean = rng.standard_normal((n, 29)).astype(np.float32)
    joint = rng.uniform(-1.1, 1.4, (n, 29))
    context = rng.uniform([.32, .4, 0., 0.], [.85, .85, .55, 3.], (n, 4))
    context[:100, 2] = 0.
    context[100:200, 0] = .65
    context[200:205, 1] = [.531, .57, .748, .75, .775]
    inputs = dict(mean=mean, joint=joint, context=context)
    expected = reference.run(None, inputs)[0]
    actual = np.concatenate([optimized.run(None, {k: v[i:i+1] for k, v in inputs.items()})[0]
                             for i in range(n)])
    pc.require(expected.shape == actual.shape == (n, 29) and np.isfinite(actual).all()
               and np.isfinite(expected).all(), "Invalid F200 trace")
    return dict(n=n, exact=bool(np.array_equal(expected, actual)),
                max_abs=float(np.abs(expected - actual).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--bundle", type=Path, default=pc.BUNDLE)
    parser.add_argument("--prior", choices=("load", "pose"), default="load")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    result = benchmark(pc.bundle(args.bundle), args.state, args.prior, args.repeats)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["equivalent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
