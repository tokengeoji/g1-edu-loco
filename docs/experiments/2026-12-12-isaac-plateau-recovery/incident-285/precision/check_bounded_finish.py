"""Verify the one-update limit and both independent native frozen panels after clean exit."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from compact_continuation import digest, read, require


def check(root):
    sys.path.insert(0, str(root / "source"))
    from simulation.isaaclab.stair_first_contact import analyze

    training = root / "training"
    session = read(training / "session.json")
    end = read(training / "compact-experiment-complete.json")
    accepted = read(training / "compact-accepted-287.json")
    origin = read(root / "compact-lineage.json")
    shape = origin["layout"]
    require(
        session["status"] == "bounded_experiment_complete"
        and session["ppo_updates"] == end["ppo_updates"] == shape["parent_update"] + 1,
        "No clean bounded exit",
    )
    pinned = Path(accepted["checkpoint"])
    child = digest(pinned)
    parent = shape["parent_sha256"]
    require(
        child == end["checkpoint_sha256"] == accepted["checkpoint_sha256"] and parent == end["parent_sha256"],
        "Bounded checkpoint mismatch",
    )
    events = [json.loads(line) for p in training.glob("progress*.jsonl") for line in p.read_text().splitlines()]
    updates = [e for e in events if e.get("event") == "ppo_update"]
    require(len(updates) == 1 and updates[0]["ppo_updates"] == session["ppo_updates"], "Wrong PPO count")
    scores = {}
    for path in training.glob("partial-traces/all-rollouts/*/receipt.json"):
        sealed = read(path)
        lanes = sealed["lanes"]
        cs = sealed["checkpoint_sha256"]
        require(cs in (child, parent), "Foreign weights")
        idx = shape["parent_update"] + int(cs == child)
        spec = lanes[0]["course_geometry"].get("command_experiment")
        prot = spec["mode"] if spec else "operator-clock-v1"
        key = f"{idx}/{sealed['policy_mode']}/{prot}"
        require(
            key not in scores and len(lanes) == 75 and sealed["status"] == "recorded",
            "Missing or duplicate native rollouts",
        )
        require(
            all(l["course_geometry"]["collider_geometry"]["lane_layout"] == "compact-yz-v1" for l in lanes),
            "Mixed layout",
        )
        require(
            digest(path) == path.parent.name
            and digest(path.with_name(sealed["dataset"]["path"])) == sealed["dataset"]["sha256"],
            "Invalid native SHA",
        )
        if sealed["policy_mode"] == "ppo_sample":
            require(
                cs == parent
                and all(
                    l["course_geometry"]["command_experiment"]
                    == {"mode": "random-speed-entry-v3", "seed": 31001, "rollout": updates[0]["rollouts_attempted"]}
                    for l in lanes
                ),
                "Wrong sample behavior",
            )
        else:
            require(
                sealed["policy_mode"] == "student_mean"
                and (
                    spec is None
                    or all(
                        l["course_geometry"]["command_experiment"]
                        == {"mode": "random-speed-entry-v3", "seed": 31001, "rollout": 0}
                        for l in lanes
                    )
                ),
                "Wrong frozen behavior",
            )
        first = analyze(path)
        stable = [
            not t["first_stair_contact_later_treads_only"]
            and l["support"]["descent_levels" if l["course"] == "down" else "ascent_levels"] >= 1
            for t, l in zip(first, lanes, strict=True)
        ]
        scores[key] = {
            "receipt": str(path),
            "receipt_sha256": path.parent.name,
            "dataset_sha256": sealed["dataset"]["sha256"],
            "attempted": len(lanes),
            "safe": sum(l["outcome"] == "complete" for l in lanes),
            "first_reached": sum(t["first_stair_contact_observed"] for t in first),
            "first_collision": sum(t["collision_on_first_stair_contact"] for t in first),
            "first_stable": sum(stable),
            "terminal_causes": dict(Counter(l["outcome"] for l in lanes)),
        }
    expected = {
        f"{i}/student_mean/{mode}"
        for i in (286, 287)
        for mode in ("random-speed-entry-v3", "operator-clock-v1")
    }
    expected.add("286/ppo_sample/random-speed-entry-v3")
    require(set(scores) == expected, "Incomplete native evidence")
    return {
        "actual_process_status": session["status"],
        "source_inventory_sha256": origin["code_inventory_sha256"],
        "parent_sha256": parent,
        "accepted_sha256": child,
        "actual_ppo_updates": len(updates),
        "rejected_rollouts": sum(e.get("event") == "ppo_rollout_retry" for e in events),
        "optimizer_steps": updates[0]["optimizer_steps_this_update"],
        "accepted_checkpoint_bytes": pinned.stat().st_size,
        "end_receipt": str(training / "compact-experiment-complete.json"),
        "end_receipt_sha256": digest(training / "compact-experiment-complete.json"),
        "panels": dict(sorted(scores.items())),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(check(args.run), indent=2) + "\n")
