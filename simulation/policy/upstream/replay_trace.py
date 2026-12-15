# Author: Codex (IIC)
"""Replay recorded lab tensors with the pinned authors' original ONNX function."""
import argparse
import importlib.util
import json
import re
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from simulation.policy.prepare import DEFAULT_MODEL, FILES, verify
from simulation.policy.upstream.check_paper_onnx import LOADER_SHA256

TOLERANCE = 1e-5


def checked_module(path, expected, name):
    verify(path.read_bytes(), expected)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AuthorInference:
    """Observe the original function's session feeds and results, without substituting tensors."""
    def __init__(self, loader, model):
        for name, digest in FILES.items():
            verify((model / name).read_bytes(), digest)
        module = checked_module(loader, LOADER_SHA256, "hiking_author_loader")
        captured = {}
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1

        class ObservedSession:
            def __init__(self, path, providers):
                self.name = Path(path).name
                self.session = ort.InferenceSession(path, options, providers=providers)

            def get_inputs(self):
                return self.session.get_inputs()

            def run(self, outputs, inputs):
                result = self.session.run(outputs, inputs)
                captured[self.name] = (next(iter(inputs.values())), result[0])
                return result

        module.ort = SimpleNamespace(get_available_providers=ort.get_available_providers,
                                     InferenceSession=ObservedSession)
        self.captured = captured
        self.policy = module.load_parkour_onnx_model(str(model / "exported"), lambda obs: obs[:, 768:],
                                                     (8, 18, 32), slice(0, 768))

    def compare(self, depth, body, embedding, actor_input, action):
        observation = np.concatenate([body.ravel(), depth.ravel()])[None]
        result = self.policy(torch.from_numpy(observation)).numpy()[0]
        encoder_in, encoder_out = self.captured["0-depth_encoder.onnx"]
        actor_in, _ = self.captured["actor.onnx"]
        np.testing.assert_array_equal(encoder_in[0], depth)
        differences = []
        for actual, original in ((embedding, encoder_out[0]), (actor_input, actor_in[0]), (action, result)):
            np.testing.assert_allclose(actual, original, rtol=0, atol=TOLERANCE, equal_nan=False)
            differences.append(float(np.max(np.abs(actual - original))))
        return np.array(differences)


def check_episode(path, author):
    meta = json.loads((path / "manifest.json").read_text())
    if meta["status"] != "COMPLETE":
        raise ValueError(f"{path}: manifest status {meta['status']}")
    n = meta["inferences"]
    with np.load(path / "policy_steps.npz") as policy, np.load(path / "depth_frames.npz") as frames:
        for source in (policy, frames):
            if source["run_id"].item() != meta["run_id"]:
                raise ValueError(f"{path}: run ID mismatch")
        if n == 0:
            return {"run_id": meta["run_id"], "observations": 0, "compared": False}
        arrays = {}
        for key, shape in dict(encoder_input=(8, 18, 32), body_history=(768,), embedding=(128,),
                               actor_input=(896,), action=(29,)).items():
            value = policy[key]
            if value.shape != (n, *shape) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"{path}: invalid {key} shape, dtype or value")
            arrays[key] = value
        np.testing.assert_array_equal(policy["inference_id"], np.arange(n))
        np.testing.assert_array_equal(frames["frame_id"], np.arange(meta["frames"]))
        times, exposures = policy["time_s"], frames["exposure_s"]
        if np.any(np.diff(times) <= 0) or np.any(np.diff(exposures) <= 0):
            raise ValueError(f"{path}: non-monotonic clock")
        # Independently reconstruct latest observed exposure at each source policy tick.
        tick = np.arange(n)
        depth_tick = np.maximum(tick[:, None] - np.arange(35, -1, -5) - meta["depth_delay_ticks"], 0)
        expected_id = np.searchsorted(exposures, times[depth_tick] + 1e-10, side="right") - 1
        if np.any(expected_id < 0):
            raise ValueError(f"{path}: missing first exposure")
        np.testing.assert_array_equal(policy["frame_id"], expected_id)
        np.testing.assert_array_equal(policy["exposure_s"], exposures[expected_id])
        np.testing.assert_array_equal(arrays["encoder_input"], frames["processed"][expected_id])
        np.testing.assert_array_equal(policy["previous_action"][0], np.zeros(29))
        np.testing.assert_array_equal(policy["previous_action"][1:], arrays["action"][:-1])
        body_tick = np.maximum(tick[:, None] - np.arange(7, -1, -1), 0)
        raw = policy["raw_body"].astype(np.float32)
        body = raw * np.repeat(np.asarray(meta["body_scales"], np.float32), [3, 3, 3, 29, 29, 29])
        np.testing.assert_array_equal(body, policy["normalized_body"])
        components = np.split(body, [3, 6, 9, 38, 67], axis=1)
        history = np.concatenate([term[body_tick].reshape(n, -1) for term in components], axis=1)
        np.testing.assert_array_equal(arrays["body_history"], history)
        errors = np.zeros(3)
        for row in range(n):
            errors = np.maximum(errors, author.compare(*(a[row] for a in arrays.values())))
    return dict(run_id=meta["run_id"], outcome=meta["outcome"], observations=n, compared=True,
                embedding_max_abs=float(errors[0]), actor_input_max_abs=float(errors[1]),
                action_max_abs=float(errors[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("loader", type=Path)
    parser.add_argument("paths", type=Path, nargs="+", help="One or more episode directories or their parent")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    author = AuthorInference(args.loader, args.model)
    paths = set()
    for base in args.paths:
        if (base / "manifest.json").is_file():
            paths.add(base)
        else:
            found = {p.parent for p in base.rglob("policy_steps.npz")}
            if not found:
                parser.error(f"no policy_steps.npz under {base}")
            paths.update(found)
    episodes = [check_episode(path, author) for path in sorted(paths)]
    by_condition = {}
    for row in episodes:
        condition = re.sub(r"-(?:s|r)[0-9]+$", "", row["run_id"])
        group = by_condition.setdefault(condition, dict(episodes=0, observations=0,
                                                       embedding_max_abs=0., actor_input_max_abs=0.,
                                                       action_max_abs=0.))
        group["episodes"] += 1
        group["observations"] += row["observations"]
        if row["compared"]:
            for key in ("embedding_max_abs", "actor_input_max_abs", "action_max_abs"):
                group[key] = max(group[key], row[key])
    print(json.dumps(dict(onnxruntime=ort.__version__, loader_sha256=LOADER_SHA256,
                          model_sha256=FILES, atol=TOLERANCE, rtol=0,
                          observations=sum(row["observations"] for row in episodes),
                          conditions=by_condition, episodes=episodes), indent=2))


if __name__ == "__main__":
    main()
