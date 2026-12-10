# Author: Codex (IIC)
"""Inventory the allocated GPU and replay one recorded MuJoCo inference with zero updates."""
import argparse
import csv
from hashlib import sha256
from importlib import metadata
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from simulation.isaaclab.prepare_usd import LAYERS, PREFIX
from simulation.policy.prepare import FILES

REFERENCE_SHA = "bd35920d75b39ee9d01dea5f065b265f785b13420153ab4fbdcd872e6e0ebef9"
UNITREE_COMMIT = "4960b84732b0c2ec593dccbfe963fda1bcd7b1e3"


def verify_gpu(expected_uuid, smi, count, cuda_name):
    rows = list(csv.reader(io.StringIO(smi.strip()), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 5 or count != 1:
        raise ValueError("Expected exactly one NVIDIA device in both NVML and CUDA")
    uuid, name, bus, driver, memory_mib = rows[0]
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", expected_uuid):
        raise ValueError("Supply the full UUID obtained from the index-1-only inventory")
    if uuid != expected_uuid or name.strip() != "NVIDIA RTX A6000" or bus != "00000000:67:00.0" or cuda_name != name.strip():
        raise ValueError(f"GPU identity mismatch: NVML {uuid} {name} at {bus}, CUDA {cuda_name}")
    return dict(uuid=uuid, model=name, pci_bus=bus, driver=driver, memory_mib=int(memory_mib), device="cuda:0")


def replay(model_dir, device):
    import numpy as np
    import torch
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    sample = HERE / "mujoco-reference.npz"
    if sha256(sample.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError("MuJoCo reference checksum mismatch")
    for name, expected in FILES.items():
        if sha256((model_dir / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Fingerprint mismatch: {name}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with np.load(sample, allow_pickle=False) as data, torch.inference_mode():
        net = StairMeanPolicy(model_dir).eval().to(device)
        body = torch.from_numpy(data["body_history"]).to(device)
        depth = torch.from_numpy(data["encoder_input"]).to(device)
        if body.shape != (1, 768) or depth.shape != (1, 8, 18, 32):
            raise ValueError("Unexpected input dimensions")
        out = {}
        for field, result in (("embedding", net.encoder(depth)), ("action", net(body, depth))):
            actual = result.cpu().numpy()
            expected = data[field]
            if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
                raise ValueError(f"Invalid {field} tensor")
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
            out[field] = float(np.max(np.abs(actual - expected)))
        return dict(run_id=str(data["run_id"]), inference_id=int(data["inference_id"][0]),
                    time_s=float(data["time_s"][0]), max_abs_error=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-uuid", default=os.getenv("G1_EXPECTED_GPU_UUID"), help="Default: GPU UUID recorded at startup")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        record = dict(status="BLOCKED", optimizer_updates=0)
        try:
            if not Path("/.dockerenv").is_file() or os.getenv("WORLD_SIZE", "1") != "1":
                raise ValueError("Expected single-process Docker execution")
            import torch
            query = "uuid,name,pci.bus_id,driver_version,memory.total"
            smi = subprocess.check_output(["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"], text=True)
            count = torch.cuda.device_count()
            expected_uuid = args.gpu_uuid or Path("/workspace/.jsj-g1-gpu-uuid").read_text().strip()
            record["gpu"] = verify_gpu(expected_uuid, smi, count, torch.cuda.get_device_name(0) if count == 1 else "")
            record["packages"] = {k: metadata.version(k) for k in ("isaaclab", "unitree_rl_lab", "torch", "onnx", "rsl-rl-lib")}
            record["isaaclab_release"] = Path("/workspace/isaaclab/VERSION").read_text().strip()
            if record["isaaclab_release"] != "2.3.0" or record["packages"]["rsl-rl-lib"] != "3.0.1":
                raise ValueError("Isaac Lab release or RSL-RL version mismatch")
            for folder, key in ((ROOT, "project_commit"), ("/workspace/unitree_rl_lab", "unitree_commit")):
                record[key] = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
                if subprocess.check_output(["git", "-C", str(folder), "status", "--porcelain", "--untracked-files=no"]):
                    raise ValueError(f"Tracked source differs from {record[key]} in {folder}")
            expected_commit = os.getenv("G1_SOURCE_COMMIT") or Path("/workspace/.jsj-g1-source-commit").read_text().strip()
            if record["project_commit"] != expected_commit:
                raise ValueError("Project revision differs from the initially selected revision")
            if record["unitree_commit"] != UNITREE_COMMIT:
                raise ValueError("Unitree revision mismatch")
            for name, expected in LAYERS.items():
                if sha256((Path("/workspace/unitree_model") / PREFIX / name).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"USD mismatch: {name}")
            record["policy"] = replay(Path("/workspace/stair-model"), "cuda:0")
            record["status"] = "RUNTIME_AND_REFERENCE_VERIFIED"
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(record, ensure_ascii=False))
    return 0 if "error" not in record else 2


if __name__ == "__main__":
    sys.exit(main())
