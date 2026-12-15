# Author: Codex (IIC)
"""Evaluate the pinned phase-one policies with the fixed operator-clock 75-condition protocol."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from simulation.isaaclab.stair_episode_archive import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--round3", type=Path, required=True, help="Full PPO 340 checkpoint")
    parser.add_argument("--round2", type=Path, required=True, help="Full PPO 345 checkpoint")
    parser.add_argument("--bootstrap", type=Path, required=True, help="Original initialization-evidence directory")
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    args = parser.parse_args()
    if not Path("/.dockerenv").is_file():
        parser.error("Run inside the Isaac simulation container")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    provenance = json.loads((args.bootstrap / "checkpoint-0000.provenance.json").read_text())
    for name, original in provenance["original_files"].items():
        if file_sha256(args.model/name) != original["sha256"]:
            raise ValueError(f"Unexpected public model file {name}")

    from simulation.policy.training_prep.stair_network import StairMeanPolicy
    from simulation.isaaclab.stair_verification import actor_digest
    import torch
    public = args.bootstrap / "checkpoint-0000.pt"
    checkpoint = torch.load(public, map_location="cpu", weights_only=True)
    if (actor_digest(checkpoint["mean_policy"]) != actor_digest(StairMeanPolicy(args.model).state_dict())
            or checkpoint["progress"]["ppo_updates"] != 0):
        raise ValueError("Bootstrap does not match the public ONNX")
    sources = [
        ("ppo340", args.round3, "fe64c800e694fef815af2b8537835dd52b17a09a9c1cc01a92d6bc9d3d5f9887"),
        ("public", public, provenance["checkpoint_sha256"]),
        ("ppo345", args.round2, "93f2a48b2c605553b74760c5b5b26f0bd8c9b63224fe65051f7000050c8c6bac"),
    ]
    # Defaults for all other task profiles, including PD/armature and domain variation.
    env = {k:v for k,v in os.environ.items() if not k.startswith("G1_STAIR_")}
    env.update(G1_STAIR_COMMAND_PROTOCOL="operator-clock-v1", G1_STAIR_SAFE_FINISH="1", G1_STAIR_MATERIAL_PHASE="1",
               G1_STAIR_SLIP_ESTIMATOR="material-displacement-v2", G1_STAIR_LANE_LAYOUT="legacy",
               G1_STAIR_RESET_PROFILE="release", OPENBLAS_NUM_THREADS="1")
    for name, src, sha in sources:
        job = root/name
        job.mkdir()
        pinned = job/"frozen.pt"
        shutil.copyfile(src, pinned)
        if file_sha256(pinned) != sha:
            raise ValueError(f"Wrong checkpoint for {name}")
        request = dict(output=str(job), model=str(args.model.resolve()), run_id="stable-step-phase1/"+name,
                       seed=31001, mode="student_mean", count=75, reset_deltas=None,
                       checkpoint=str(pinned), checkpoint_sha256=sha)
        (job/"request.json").write_text(json.dumps(request))
    for name, _, _ in sources:
        job = root/name
        with (job/"console.log").open("w") as log:
            subprocess.run([sys.executable, "-u", "-m", "simulation.isaaclab.stair_width_evaluation", str(job),
                            "--owner-pid", str(os.getpid()), "--device", "cuda:0", "--headless", "--enable_cameras"],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads((job/"result.json").read_text())
        receipts = list((job/"partial-traces/all-rollouts").glob("*/receipt.json"))
        if result["optimizer_steps"] != 0 or len(receipts) != 1:
            raise ValueError(f"Incomplete frozen evaluation {name}")
        subprocess.run([sys.executable, "-m", "simulation.isaaclab.stair_support_calibration",
                        str(receipts[0]), str(job/"metrics")], env=env, check=True)


if __name__ == "__main__":
    main()
