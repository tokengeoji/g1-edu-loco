#!/usr/bin/env python3
"""Convert G1 StairMeanPolicy PyTorch checkpoints (.pt) to opset-17 ONNX and verify PyTorch vs ORT parity.

Default usage (converts both GPU 0 and GPU 1 checkpoints):
  python3 export_pt_to_onnx.py

Single checkpoint usage:
  python3 export_pt_to_onnx.py --checkpoint ./checkpoints/gpu0_u100.pt --output-dir ./models/gpu0_u100
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
PREFERRED_PYTHONS = [
    Path.home() / "miniconda3/envs/g1-rpl-gym/bin/python",
    Path.home() / "miniconda3/envs/g1-rpl-edu-front/bin/python",
]


def _ensure_export_env():
    """Re-exec with a local conda Python that has torch>=2.0, onnx, and onnxruntime if needed."""
    if os.environ.get("G1_EXPORT_REEXEC") == "1":
        return
    needs_switch = False
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
        import torch

        major = int(torch.__version__.split(".", 1)[0])
        if major < 2:
            needs_switch = True
    except Exception:
        needs_switch = True

    if needs_switch:
        for candidate in PREFERRED_PYTHONS:
            if candidate.is_file() and str(candidate) != sys.executable:
                env = os.environ.copy()
                env["G1_EXPORT_REEXEC"] = "1"
                os.execve(str(candidate), [str(candidate), str(Path(__file__).resolve()), *sys.argv[1:]], env)


_ensure_export_env()

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

PUBLIC_ENV_YAML = HERE / "models/public_stair/params/env.yaml"
PUBLIC_ENV_YAML_SHA256 = "a024428440bbb4d5324e18fb0b24fbcca743e08210f960657d8f82055103c69e"
OPSET_VERSION = 17
MAX_ORT117_IR_VERSION = 9
PARITY_TOLERANCE = 1e-5
NUM_RANDOM_TESTS = 5


class StairMeanPolicy(nn.Module):
    """Term-major [B,768] body plus [B,8,18,32] depth; forward returns [B,29] raw means."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(8, 4, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2304, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.actor = nn.Sequential(
            nn.Linear(896, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 29),
        )

    def forward(self, body_history, depth_history):
        features = self.encoder(depth_history)
        return self.actor(torch.cat((body_history, features), dim=1))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_checkpoint(ckpt_path):
    return torch.load(ckpt_path, map_location="cpu", weights_only=True)


def _export_module(module, dummy_input, target_path, *, opset=OPSET_VERSION):
    target_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        module,
        dummy_input,
        str(target_path),
        input_names=["obs"],
        output_names=["output"],
        opset_version=opset,
        do_constant_folding=True,
    )
    model = onnx.load(str(target_path))
    if not any(item.domain == "" and item.version == opset for item in model.opset_import):
        raise ValueError(f"Unexpected ONNX opset in {target_path}")
    if model.ir_version > MAX_ORT117_IR_VERSION:
        model.ir_version = MAX_ORT117_IR_VERSION
        onnx.save(model, str(target_path))
    onnx.checker.check_model(model)
    return int(model.ir_version)


def _verify_parity(net, encoder_path, actor_path, *, n_samples=NUM_RANDOM_TESTS, tol=PARITY_TOLERANCE):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    enc_sess = ort.InferenceSession(str(encoder_path), opts, providers=["CPUExecutionProvider"])
    act_sess = ort.InferenceSession(str(actor_path), opts, providers=["CPUExecutionProvider"])
    enc_in_name = enc_sess.get_inputs()[0].name
    act_in_name = act_sess.get_inputs()[0].name

    rng = torch.Generator().manual_seed(20261216)
    enc_diffs = []
    act_diffs = []
    e2e_diffs = []

    with torch.no_grad():
        for _ in range(n_samples):
            depth = torch.rand((1, 8, 18, 32), generator=rng, dtype=torch.float32)
            body = torch.randn((1, 768), generator=rng, dtype=torch.float32)
            actor_in = torch.randn((1, 896), generator=rng, dtype=torch.float32)

            pt_enc = net.encoder(depth).numpy()
            ort_enc = enc_sess.run(None, {enc_in_name: depth.numpy()})[0]
            enc_diffs.append(float(np.max(np.abs(pt_enc - ort_enc))))

            pt_act = net.actor(actor_in).numpy()
            ort_act = act_sess.run(None, {act_in_name: actor_in.numpy()})[0]
            act_diffs.append(float(np.max(np.abs(pt_act - ort_act))))

            pt_e2e = net(body, depth).numpy()
            ort_e2e = act_sess.run(
                None,
                {act_in_name: np.concatenate([body.numpy(), ort_enc], axis=1).astype(np.float32)},
            )[0]
            e2e_diffs.append(float(np.max(np.abs(pt_e2e - ort_e2e))))

    summary = {
        "num_random_inputs": n_samples,
        "tolerance": tol,
        "encoder_max_abs_diff": max(enc_diffs),
        "actor_max_abs_diff": max(act_diffs),
        "end_to_end_max_abs_diff": max(e2e_diffs),
        "encoder_per_sample_diffs": enc_diffs,
        "actor_per_sample_diffs": act_diffs,
        "end_to_end_per_sample_diffs": e2e_diffs,
    }
    worst = max(summary["encoder_max_abs_diff"], summary["actor_max_abs_diff"], summary["end_to_end_max_abs_diff"])
    if not np.isfinite(enc_diffs + act_diffs + e2e_diffs).all() or worst >= tol:
        raise ValueError(f"PyTorch vs ONNXRuntime parity check failed: worst max_abs_diff={worst:.3e} >= {tol:.1e}")
    return summary


def export_checkpoint(ckpt_path, output_dir, *, opset=OPSET_VERSION):
    ckpt_path = Path(ckpt_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    torch.set_num_threads(1)
    ckpt_sha = sha256_file(ckpt_path)
    ck = _load_checkpoint(ckpt_path)
    if not isinstance(ck, dict) or "mean_policy" not in ck:
        raise KeyError(f"Checkpoint {ckpt_path} does not contain 'mean_policy' state_dict (keys: {list(ck) if isinstance(ck, dict) else type(ck)})")

    update = ck.get("metrics", {}).get("update")
    if ckpt_path.name in {"gpu0_u100.pt", "gpu1_u100.pt"} and update is not None and update != 100:
        raise ValueError(f"{ckpt_path.name}: expected update 100, found {update}")
    net = StairMeanPolicy().eval()
    net.load_state_dict(ck["mean_policy"], strict=True)

    exported_dir = output_dir / "exported"
    encoder_path = exported_dir / "0-depth_encoder.onnx"
    actor_path = exported_dir / "actor.onnx"

    enc_ir = _export_module(net.encoder, torch.zeros((1, 8, 18, 32), dtype=torch.float32), encoder_path, opset=opset)
    act_ir = _export_module(net.actor, torch.zeros((1, 896), dtype=torch.float32), actor_path, opset=opset)

    parity = _verify_parity(net, encoder_path, actor_path)

    # Copy verified params/env.yaml so each exported model directory is self-contained.
    env_dst = output_dir / "params" / "env.yaml"
    if not env_dst.is_file() and PUBLIC_ENV_YAML.is_file() and sha256_file(PUBLIC_ENV_YAML) == PUBLIC_ENV_YAML_SHA256:
        env_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PUBLIC_ENV_YAML, env_dst)

    files = {
        encoder_path.name: sha256_file(encoder_path),
        actor_path.name: sha256_file(actor_path),
    }
    metadata = {
        "checkpoint": ckpt_path.name,
        "checkpoint_path": str(ckpt_path),
        "sha256": ckpt_sha,
        "opset_version": opset,
        "ir_version": {"encoder": enc_ir, "actor": act_ir},
        "torch_version": torch.__version__,
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "policy": "frozen deterministic mean (StairMeanPolicy, strict=True)",
        "files": files,
        "parity": parity,
        "progress": ck.get("progress"),
        "update": update,
    }
    (output_dir / "export.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[OK] {ckpt_path.name} -> {exported_dir}\n"
        f"     checkpoint SHA-256 : {ckpt_sha}\n"
        f"     encoder    SHA-256 : {files['0-depth_encoder.onnx']} (opset={opset}, ir={enc_ir})\n"
        f"     actor      SHA-256 : {files['actor.onnx']} (opset={opset}, ir={act_ir})\n"
        f"     parity (5 random)  : enc={parity['encoder_max_abs_diff']:.3e}, "
        f"act={parity['actor_max_abs_diff']:.3e}, e2e={parity['end_to_end_max_abs_diff']:.3e} (< {PARITY_TOLERANCE:.0e})",
        flush=True,
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="single .pt checkpoint path")
    parser.add_argument("--output-dir", type=Path, help="output model directory (contains exported/)")
    parser.add_argument("--opset", type=int, default=OPSET_VERSION)
    args = parser.parse_args()

    if args.checkpoint or args.output_dir:
        if not (args.checkpoint and args.output_dir):
            parser.error("Provide both --checkpoint and --output-dir together")
        pairs = [(args.checkpoint, args.output_dir)]
    else:
        pairs = [
            (HERE / "checkpoints/gpu0_u100.pt", HERE / "models/gpu0_u100"),
            (HERE / "checkpoints/gpu1_u100.pt", HERE / "models/gpu1_u100"),
        ]

    missing = [str(ckpt) for ckpt, _ in pairs if not Path(ckpt).is_file()]
    if missing:
        print("ERROR: Missing checkpoint file(s):", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        sys.exit(2)

    for ckpt, out_dir in pairs:
        export_checkpoint(ckpt, out_dir, opset=args.opset)


if __name__ == "__main__":
    main()
