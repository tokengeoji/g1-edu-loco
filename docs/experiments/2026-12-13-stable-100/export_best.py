# Author: Codex (IIC)
"""Select on the fixed 75-course panel and verify deterministic ONNX inferences."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch

from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_official_verify import TOLERANCE
from simulation.isaaclab.stair_train import replace_json
from simulation.isaaclab.stair_verification import actor_digest
from simulation.policy.prepare import FILES, verify
from simulation.policy.training_prep.stair_network import StairMeanPolicy


def candidate(run, index):
    panel = json.loads((run / f"fixed-{index:06}.json").read_text())
    ck = run / f"update-{index:06}.pt"
    if len(panel["lanes"]) != 75 or panel["update"] != index or file_sha256(ck) != panel["checkpoint_sha256"]:
        raise ValueError("Checkpoint and 75-lane evaluation receipt differ")
    lanes = panel["lanes"]
    return dict(update=index, safe=sum(l["safe"] for l in lanes), steps_150=sum(l["reached"] for l in lanes),
                collisions=sum(l["first_tread"] or l["departure_lip"] for l in lanes),
                checkpoint_sha256=panel["checkpoint_sha256"])


def export_verify(run, out, config):
    candidates = [candidate(run, u) for u in (50, 100)]
    best = max(candidates, key=lambda c: (c["safe"], c["steps_150"], -c["collisions"], -c["update"]))
    export_checkpoint(run, out, config, best, candidates)


def export_checkpoint(run, out, config, best, candidates, *, expected_lanes=75, selection_order=None):
    if out.exists():
        raise FileExistsError(out)
    index = best["update"]
    ck = torch.load(run / f"update-{index:06}.pt", weights_only=True, map_location="cpu")
    torch.set_num_threads(1)
    net = StairMeanPolicy().eval()
    net.load_state_dict(ck["mean_policy"], strict=True)
    digest = actor_digest(net.state_dict())
    if digest != ck["metrics"]["after"]["actor"]:
        raise ValueError("Actor weights differ from the training ledger")
    sample_path = run / f"fixed-inputs-{index:06}.npz"
    panel = json.loads((run / f"fixed-{index:06}.json").read_text())
    if file_sha256(sample_path) != panel["policy_inputs_sha256"]:
        raise ValueError("Measured inputs differ from the strict evaluation receipt")
    with np.load(sample_path, allow_pickle=False) as f:
        if str(f["checkpoint_sha256"]) != best["checkpoint_sha256"] or set(f["slot"]) != set(range(expected_lanes)):
            raise ValueError("Incomplete fixed panel samples or wrong checkpoint")
        body, depth, native = f["body_history"], f["depth_history"], f["raw_action"]
    if body.shape != (len(native), 768) or depth.shape != (len(native), 8, 18, 32) or native.shape[1:] != (29,):
        raise ValueError("Invalid measured sample shapes")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work:
        package = Path(work) / "policy"
        split = package / "exported"
        split.mkdir(parents=True)
        (package / "params").mkdir()
        env_bytes = verify(config.read_bytes(), FILES["params/env.yaml"])
        (package / "params/env.yaml").write_bytes(env_bytes)
        body_example, depth_example = torch.from_numpy(body[:1]), torch.from_numpy(depth[:1])
        with torch.no_grad():
            torch.onnx.export(net, (body_example, depth_example), package / "stair_mean.onnx", opset_version=17,
                              input_names=["body_history", "depth_history"], output_names=["raw_action"],
                              dynamic_axes={k: {0: "batch"} for k in ("body_history", "depth_history", "raw_action")})
            for name, module, example in (("0-depth_encoder", net.encoder, depth_example),
                                          ("actor", net.actor, torch.cat((body_example, net.encoder(depth_example)), 1))):
                torch.onnx.export(module, example, split / (name + ".onnx"), opset_version=17,
                                  input_names=["input"], output_names=["output"])
        files = {str(p.relative_to(package)): file_sha256(p) for p in sorted(package.rglob("*")) if p.is_file()}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        def session(path):
            onnx.checker.check_model(str(path))
            return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        joined = session(package / "stair_mean.onnx")
        encoder, actor = (session(split / n) for n in ("0-depth_encoder.onnx", "actor.onnx"))
        per_axis = {key: np.zeros(29) for key in ("joined_torch", "split_torch", "joined_recorded_gpu", "split_recorded_gpu")}
        with torch.no_grad():
            for b, d, a in zip(body, depth, native, strict=True):
                b, d = b[None], d[None]
                joined_action, = joined.run(None, {"body_history": b, "depth_history": d})
                latent, = encoder.run(None, {"input": d})
                split_action, = actor.run(None, {"input": np.concatenate((b, latent), axis=1)})
                expected = net(torch.from_numpy(b), torch.from_numpy(d)).numpy()
                for key, x, y in (("joined_torch", joined_action, expected), ("split_torch", split_action, expected),
                                  ("joined_recorded_gpu", joined_action, a), ("split_recorded_gpu", split_action, a)):
                    per_axis[key] = np.maximum(per_axis[key], np.abs(x-y)[0])
        errors = {k: float(v.max()) for k, v in per_axis.items()}
        if not all(np.isfinite(v) and v <= TOLERANCE for v in errors.values()):
            raise ValueError(f"ONNX absolute error above {TOLERANCE}: {errors}")
        replace_json(package / "parity.json", dict(update=index, candidates=candidates, checkpoint_sha256=best["checkpoint_sha256"],
                     mean_policy_sha256=digest, selection_order=selection_order or ["safe", "steps_150", "fewer_first_collisions", "earlier_update"],
                     inputs_sha256=file_sha256(sample_path), measured_observations=len(body), lanes=expected_lanes, axes=29,
                     torch=str(torch.__version__), ort=ort.__version__, opset=17, absolute_tolerance=TOLERANCE,
                     max_abs=errors, per_joint_max_abs={k: v.tolist() for k,v in per_axis.items()}, files=files))
        package.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--config", type=Path, default=Path("/workspace/stair-model/params/env.yaml"))
    args = p.parse_args()
    export_verify(args.run, args.output, args.config)
