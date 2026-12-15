# Author: Codex (IIC)
"""Evaluate a frozen Stair policy with fixed, randomized, or readiness-adjusted commands."""
import argparse
import json
import os
from pathlib import Path

from simulation.isaaclab.stair_command import ASCENT_SWEEP_EVAL, OPERATOR_CLOCK_PROTOCOL, OBSERVED_SWING_EVAL, PLANTED_RESTART_EVAL

ENTRY_ARMS = ("random-speed-entry-v1", "random-speed-entry-v2", "random-speed-entry-v3")
SCORED_ENTRY_ARMS = (*ENTRY_ARMS, ASCENT_SWEEP_EVAL, PLANTED_RESTART_EVAL, OBSERVED_SWING_EVAL)
ARMS = ("fixed", "random-speed-v1", ENTRY_ARMS[0])


def run(args):
    import torch
    from simulation.isaaclab.stair_train import file_digest, replace_json
    from simulation.isaaclab.stair_width_evaluation import isolated_rollout

    if (os.environ.get("G1_STAIR_SAFE_FINISH") != "1"
            or os.environ.get("G1_STAIR_COMMAND_PROTOCOL") != OPERATOR_CLOCK_PROTOCOL
            or os.environ.get("G1_STAIR_LANE_LAYOUT") != args.lane_layout):
        raise ValueError("The panel requires safe finish, operator clock and the explicitly requested 75-lane layout")
    parent = args.checkpoint.resolve(strict=True)
    if file_digest(parent) != args.sha256:
        raise ValueError("Frozen checkpoint digest mismatch")
    info = torch.load(parent, map_location="cpu", weights_only=True)["progress"]
    if (info["ppo_updates"], info["initialization_mode"]) != (args.update, "author-stair-onnx-finetune-v1"):
        raise ValueError("Unexpected source checkpoint or PPO update")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    experiment = {} if args.arm == "fixed" else {
        "command_experiment": {"mode": args.arm, "seed": args.seed, "rollout": args.rollout},
    }
    reports, metadata = isolated_rollout(out, args.model, args.arm, args.seed, "student_mean", 75,
                                        parent, args.sha256, **experiment)
    rec = metadata["episode_archive"]
    receipt = out / "partial-traces" / rec["receipt_path"]
    manifest = json.loads(receipt.read_text())
    if (len(reports) != 75 or rec["receipt_sha256"] != file_digest(receipt)
            or manifest["checkpoint_sha256"] != args.sha256 or manifest["seed"] != args.seed
            or manifest["policy_mode"] != "student_mean"
            or file_digest(receipt.parent / manifest["dataset"]["path"]) != rec["dataset_sha256"]):
        raise ValueError("Incomplete or unexpected frozen evaluation archive")
    if any(lane['course_geometry']['collider_geometry']['lane_layout'] != args.lane_layout for lane in manifest['lanes']):
        raise ValueError("Frozen evaluator did not use its requested physical arrangement")
    replace_json(out / "verified.json", dict(lane_layout=args.lane_layout, arm=args.arm, update=args.update, seed=args.seed, rollout=args.rollout,
                 optimizer_steps=0, checkpoint_sha256=args.sha256, receipt=str(receipt),
                 receipt_sha256=rec["receipt_sha256"], dataset_sha256=rec["dataset_sha256"],
                 actor_sha256=manifest["behavior_policy_sha256"], command_experiment=metadata.get("command_experiment")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=(*ARMS, *SCORED_ENTRY_ARMS[1:]), required=True)
    parser.add_argument("--lane-layout", choices=("legacy", "compact-yz-v1"), default="legacy")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=31001)
    parser.add_argument("--rollout", type=int, default=0)
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    run(parser.parse_args())
