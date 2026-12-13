"""Recount a frozen primary or curriculum panel from the accepted physical contacts."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_course import strict_course_report_valid
from simulation.isaaclab.stair_first_contact import analyze
from simulation.isaaclab.stair_slip import MATERIAL_GAIT_RULE_ID


def score(receipt):
    manifest = json.loads(receipt.read_bytes())
    with receipt.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if (digest != receipt.parent.name or manifest["status"] != "recorded"
            or manifest["policy_mode"] != "student_mean" or manifest["gait_rule_id"] != MATERIAL_GAIT_RULE_ID):
        raise ValueError("Expected a sealed deterministic material-policy rollout")
    first_contacts = analyze(receipt)  # Rechecks raw data SHA and the physical impulse behind each terminal collision.
    path = receipt.parent / manifest["dataset"]["path"]
    with np.load(path, allow_pickle=False) as raw:
        if not np.array_equal(raw["action_raw_action"], raw["action_behavior_mean"]):
            raise ValueError("Evaluation contains sampled actions")
        initial = raw["action_episode_tick"] == 0
        if not np.array_equal(raw["action_slot"][initial], np.arange(75)):
            raise ValueError("Ambiguous evaluation start")
        initial_input_hash = sha256(raw["action_body_history"][initial].tobytes()
                                    + raw["action_depth_history_sha256"][initial].tobytes()).hexdigest()
    by_course, cells = {}, []
    for lane, contact in zip(manifest["lanes"], first_contacts, strict=True):
        kind = lane["course"]
        support, config = lane["support"], lane["course_geometry"]
        safe = bool(strict_course_report_valid(support, expected_rule_id=MATERIAL_GAIT_RULE_ID))
        if safe != (lane["outcome"] == "complete") or safe != lane["success"]:
            raise ValueError("Safe completion disagrees with guard record")
        if safe and (support["stopped_s"] < 1. or support["bilateral_stop_contact_s"] < 1.
                     or (kind != "down" and support["ascent_levels"] != 4)
                     or (kind != "up" and support["descent_levels"] != 4)):
            raise ValueError("Incomplete support or bilateral stop")
        row = dict(slot=lane["slot"], course=kind, rise_m=lane["rise_m"], going_m=lane["going_m"],
                   reached=int(contact["first_stair_contact_observed"]),
                   first_collision=int(contact["collision_on_first_stair_contact"]),
                   first_stable=int(not contact["first_stair_contact_later_treads_only"] and
                                    support["descent_levels" if kind == "down" else "ascent_levels"] >= 1),
                   four_ascent=int(support["ascent_levels"] == 4),
                   safe=int(safe), outcome=lane["outcome"])
        cells.append(row)
        group = by_course.setdefault(kind, dict(trials=0, reached=0, first_collision=0, first_stable=0,
                                               four_ascent=0, safe=0, horizon_s=config["horizon_s"]))
        if config["horizon_s"] != group["horizon_s"]:
            raise ValueError("Inconsistent horizon")
        group["trials"] += 1
        for key in ("reached", "first_collision", "first_stable", "four_ascent", "safe"):
            group[key] += row[key]
    requested_conditions = {(kind, rise, going) for kind in ("up","down","continuous")
                            for rise in (.05,.065,.1,.15,.2) for going in (.25,.26,.275,.29,.3)}
    if {(r["course"],r["rise_m"],r["going_m"]) for r in cells} != requested_conditions or len(cells) != 75:
        raise ValueError("Expected exactly the 75 requested conditions")
    return dict(run_id=manifest["run_id"], seed=manifest["seed"], checkpoint_sha256=manifest["checkpoint_sha256"],
                policy_mode=manifest["policy_mode"], command=manifest["lanes"][0]["course_geometry"]["command_protocol"],
                initial_input_hash=initial_input_hash, trials=75, by_course=by_course, cells=cells,
                counts={key:sum(r[key] for r in cells) for key in ("reached","first_collision","first_stable","safe")},
                terminal_causes=dict(Counter(r["outcome"] for r in cells)), receipt=str(receipt),
                receipt_sha256=digest, dataset=str(path), dataset_sha256=manifest["dataset"]["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(score(args.receipt), indent=2) + "\n")
