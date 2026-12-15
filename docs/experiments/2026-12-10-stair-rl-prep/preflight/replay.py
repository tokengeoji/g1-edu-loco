# Author: Codex (IIC)
"""No-update PyTorch replay and name/order/target check against original LAB episodes."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import onnx
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from simulation.policy.prepare import FILES, verify
from simulation.policy.training_prep.stair_network import StairMeanPolicy

ATOL = 1e-5
CAPS = ROOT / "docs/experiments/2026-12-09-hiking-reproduction/hardware-capability.csv"


def errors(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Unexpected shape or non-finite tensor")
    return np.abs(actual - expected)


def joint_mapping(cmd, actions, rows):
    order = [r["item"] for r in rows]
    if list(cmd["joint_names"]) != order or sorted(int(r["sdk"]) for r in rows) != list(range(29)):
        raise ValueError("Joint name/index contract mismatch")
    sdk = [int(r["sdk"]) for r in rows]
    def column(key):
        return np.array([float(r[key]) for r in rows])
    signs = column("actor_to_mj_sign")
    # Reorder the signed target into SDK order, then read back by each recorded joint name.
    mapped = np.empty_like(actions, dtype=np.float64)
    mapped[:, sdk] = (column("q_default_actor_rad") + column("action_scale_rad") * actions) * signs
    np.testing.assert_array_equal(signs, cmd["signs"])
    lo, hi = column("lower_rad"), column("upper_rad")
    clipped = np.clip(mapped[:, sdk], lo, hi)
    prev, step = cmd["previous_target_rad"], column("target_delta_rad_per_20ms")
    final = np.clip(clipped, prev - step, prev + step)
    return max(float(errors(mapped[:, sdk], cmd["mapped_target_rad"]).max()),
               float(errors(clipped, cmd["position_clipped_rad"]).max()),
               float(errors(final, cmd["applied_target_rad"]).max()))


def run(args):
    with CAPS.open() as f:
        joints = sorted((r for r in csv.DictReader(f) if r["category"] == "joint"),
                        key=lambda r: int(r["actor_index"]))
    if [int(r["actor_index"]) for r in joints] != list(range(29)):
        raise ValueError("Expected 29 unique actor axes")
    if sorted(args.fixtures) != sorted(set(args.fixtures)):
        raise ValueError("Duplicate episode selection")
    if args.fixtures:
        episodes = [args.matrix / rid.split("-")[0] / rid for rid in args.fixtures]
    else:
        episodes = sorted(p.parent for p in args.matrix.glob("M*/M*/policy_steps.npz"))
    if not episodes or args.batch < 1:
        raise ValueError("Expected at least one run and a positive batch size")
    # Disable reduced-precision kernels for the fixed absolute error contract.
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = StairMeanPolicy(args.model).to(args.device).eval()
    maxima = Counter()
    counts = Counter()
    outcomes = Counter()
    worst = {}
    trace_hashes = hashlib.sha256()
    nsteps = 0
    with torch.inference_mode():
        for episode in episodes:
            meta = json.loads((episode / "result.json").read_text())
            with np.load(episode / "policy_steps.npz", allow_pickle=False) as data, \
                 np.load(episode / "commands.npz", allow_pickle=False) as cmd:
                if str(data["run_id"]) != episode.name or str(cmd["run_id"]) != episode.name:
                    raise ValueError(f"Run ID mismatch in {episode}")
                t, depth, body = data["time_s"], data["encoder_input"], data["body_history"]
                if not len(t) or t[0] != 0 or not np.all(np.diff(t) > 0):
                    raise ValueError("Missing reset or non-increasing policy clock")
                embedding, actor_input, action = data["embedding"], data["actor_input"], data["action"]
                np.testing.assert_array_equal(data["inference_id"], np.arange(len(t)))
                np.testing.assert_array_equal(cmd["inference_id"], np.arange(len(t)))
                np.testing.assert_array_equal(cmd["time_s"], t)
                np.testing.assert_array_equal(depth[0], np.repeat(depth[0, :1], 8, axis=0))
                max_joint_error = joint_mapping(cmd, action, joints)
                maxima["target_mapping_rad"] = max(maxima["target_mapping_rad"], max_joint_error)
                for start in range(0, len(t), args.batch):
                    batch = slice(start, start + args.batch)
                    inp = torch.from_numpy(depth[batch]).to(args.device)
                    b = torch.from_numpy(body[batch]).to(args.device)
                    emb = model.encoder(inp)
                    combined = torch.cat((b, emb), dim=1)
                    # Compare the public module entry point and the two exposed numerical boundaries.
                    result = model(b, inp)
                    for key, real, ref in (("embedding", emb, embedding), ("actor_input", combined, actor_input),
                                           ("action", result, action)):
                        diff = errors(real.cpu().numpy(), ref[batch])
                        index, component = np.unravel_index(diff.argmax(), diff.shape)
                        err = float(diff[index, component])
                        if key not in worst or err > maxima[key]:
                            maxima[key] = err
                            worst[key] = dict(run_id=episode.name, inference_id=int(start + index), component=int(component))
                        counts[key] += int(np.count_nonzero(diff.max(axis=1) > ATOL))
                nsteps += len(t)
            outcomes[meta["outcome"]] += 1
            for filename in ("policy_steps.npz", "commands.npz"):
                path = episode / filename
                trace_hashes.update(f"{episode.name}/{filename} {hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    for name, sha in FILES.items():
        verify((args.model / name).read_bytes(), sha)
    passed = not any(counts.values()) and maxima["target_mapping_rad"] <= 1e-10
    return dict(schema=1, status="PASS" if passed else "FAIL", device=args.device, batch=args.batch,
                fp32_tf32=False, python=platform.python_version(), torch=str(torch.__version__),
                onnx=onnx.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                hardware=torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
                episodes=len(episodes), outcomes=dict(outcomes), inferences=nsteps, resets_checked=len(episodes),
                mean_policy_parameters=sum(p.numel() for p in model.parameters()), updates=0,
                abs_tol=ATOL, relative_tol=0, map_abs_tol_rad=1e-10,
                max_abs=dict(maxima), worst=worst, inference_rows_exceeding_tolerance=dict(counts),
                run_ids=args.fixtures or "all recorded LAB matrix runs", input_files_digest=trace_hashes.hexdigest(),
                release_sha256=FILES, hardware_table_sha256=hashlib.sha256(CAPS.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--fixtures", nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    result = run(args := parser.parse_args())
    with args.output.open("x") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(result["status"], result["inferences"], result["max_abs"])
    sys.exit(result["status"] != "PASS")
