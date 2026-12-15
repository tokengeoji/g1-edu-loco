"""Reuse or evaluate a sealed PPO control update with its original material runner."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

SPEC = {"mode": "random-speed-entry-v3", "seed": 31001, "rollout": 0}


def find_native(training, sha):
    root = training / "partial-traces"
    index = root / "all-rollouts/index.jsonl"
    for line in index.read_text().splitlines():
        row = json.loads(line)
        if row["policy_mode"] != "student_mean" or row["checkpoint_sha256"] != sha:
            continue
        path = root / row["receipt_path"]
        receipt = json.loads(path.read_text())
        if (
            receipt["status"] == "recorded"
            and receipt["seed"] == 31001
            and len(receipt["lanes"]) == 75
            and all(r["course_geometry"].get("command_experiment") == SPEC for r in receipt["lanes"])
            and all(
                r["course_geometry"]["collider_geometry"]["lane_layout"] == "legacy"
                for r in receipt["lanes"]
            )
        ):
            return path
    return None


def select(training, area, source):
    held = area / "pinned-287.json"
    while not held.exists():
        time.sleep(6)
    pinned = json.loads(held.read_bytes())
    sha = pinned["sha256"]
    saved = area / "eval-v3"
    while True:
        native = find_native(training, sha)
        if native is not None:
            return dict(method="reuse_native", receipt=str(native))
        if (saved / "verified.json").exists():
            verified = json.loads((saved / "verified.json").read_bytes())
            if verified["checkpoint_sha256"] != sha:
                raise ValueError("Preexisting fixed evaluator used another checkpoint")
            return dict(method="separate_fixed_panel", receipt=verified["receipt"])
        if saved.exists():
            raise RuntimeError(
                "A separate evaluation directory already exists; inspect its worker and receipt"
            )
        memory_mib = int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
            ).strip()
        )
        others = []
        for f in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                params = f.read_bytes().split(b"\x00")
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
            if b"simulation.isaaclab.stair_width_evaluation" in params:
                others.append(int(f.parent.name))
        if memory_mib >= 12000 and not others:
            break
        print("waiting for native evaluated receipt or evaluator headroom", memory_mib, others, flush=True)
        time.sleep(15)
    command = [
        "/isaac-sim/python.sh",
        "-u",
        "-m",
        "simulation.isaaclab.stair_entry_evaluation",
        "--arm",
        SPEC["mode"],
        "--checkpoint",
        pinned["checkpoint"],
        "--sha256",
        sha,
        "--update",
        "287",
        "--seed",
        "31001",
        "--rollout",
        "0",
        "--output",
        str(saved),
    ]
    environment = dict(
        os.environ,
        G1_STAIR_SAFE_FINISH="1",
        G1_STAIR_COMMAND_PROTOCOL="operator-clock-v1",
        G1_STAIR_LANE_LAYOUT="legacy",
        G1_STAIR_SLIP_ESTIMATOR="material-displacement-v2",
        G1_STAIR_MATERIAL_PHASE="1",
        PYTHONPATH=str(source),
    )
    with (area / "control-eval.log").open("x") as log:
        subprocess.run(
            command, check=True, cwd=source, env=environment, stdout=log, stderr=subprocess.STDOUT
        )
    return dict(
        method="separate_fixed_panel",
        receipt=json.loads((saved / "verified.json").read_bytes())["receipt"],
        gpu_free_mib_before_launch=memory_mib,
        source_checkout=str(source),
        native_pending_75_workers=others,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "area", "source"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    choice = select(args.training, args.area, args.source)
    out = args.area / "selected-panel.json"
    if not out.exists():
        with out.open("x") as f:
            json.dump(choice, f, indent=2)
            f.write("\n")
