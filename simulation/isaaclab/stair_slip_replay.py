# Author: Codex (IIC)
"""Replay every accepted loaded point-speed integral and independently audit recorded finishes."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_contact_motion import LEGACY, RULE_IDS, estimator_from_rule
from simulation.isaaclab.stair_course import IMPACT_GAIT_RULE_ID
from simulation.isaaclab.stair_slip import DT, SAFE_GAIT_RULE_ID, LoadedFootSlip, slip_criteria, slip_report_valid

LOAD_FEATURES = ["normal_n", "top_normal_n", "top_normal_times_slip_n_m_s"]


def replay_loads(ticks, loads, threshold, accepted, method=LEGACY):
    if (not np.array_equal(ticks, np.arange(1, accepted + 1)) or loads.ndim != 4
            or loads.shape[:2] != (accepted, 2) or loads.shape[-1] != 3):
        raise ValueError("Slip archive requires contiguous accepted ticks and both feet's three contact statistics")
    if not np.isfinite(loads).all() or (loads < 0).any() or (loads[..., 1] > loads[..., 0] + 1e-9).any():
        raise ValueError("Invalid force or tangential measurement in contact archive")
    loads = loads.sum(axis=2)
    monitor = LoadedFootSlip(method)
    for tick, row in zip(ticks.tolist(), loads, strict=True):
        monitor.observe(tick, row[:, 1], row[:, 2], threshold)
    return monitor.report()


def slip_regrade(receipt_path):
    from simulation.isaaclab.stair_episode_analysis import _verify_finish

    path = Path(receipt_path)
    receipt = json.loads(path.read_text())
    if (receipt.get("status") != "recorded" or receipt.get("archive_kind") != "all_started_episodes"
            or receipt.get("foot_surface_load_features") != LOAD_FEATURES or receipt.get("physics_dt_s") != DT
            or receipt.get("gait_rule_id") not in (IMPACT_GAIT_RULE_ID, SAFE_GAIT_RULE_ID)):
        raise ValueError("Incompatible simulator evidence for slip regrade")
    file = path.parent / receipt["dataset"]["path"]
    with file.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != receipt["dataset"]["sha256"]:
            raise ValueError("Slip archive digest differs from its receipt")
    with np.load(file, allow_pickle=False) as archive:
        slots = archive["physics_slot"]
        ticks = archive["physics_accepted_tick"]
        loads = archive["physics_foot_surface_load"]
        if len(receipt["surface_names"]) != loads.shape[2]:
            raise ValueError("Surface declarations do not match contact streams")
        # These extra streams allow independent verification of ordered steps, balance and the landing.
        physics = {}
        actions = {}
        if any(lane["outcome"] == "complete" for lane in receipt["lanes"]):
            for name in ("foot_pose", "torso_pose", "torso_vel", "forbidden_normal_n", "route_exit",
                         "nonfoot_upward_load_by_link", "action_tick"):
                physics[name] = archive["physics_" + name]
            for name in ("slot", "command", "episode_tick"):
                actions[name] = archive["action_" + name]
    results = []
    methods = set()
    for i, lane in enumerate(receipt["lanes"]):
        if lane["slot"] != i or lane["accepted_ticks"] != lane["stream_rows"]["physics"]:
            raise ValueError("Unmatched slip lane identity or physics clock")
        mask = slots == i
        accepted, threshold = lane["accepted_ticks"], lane["support"]["support_threshold_n"]
        criteria = lane.get("course_geometry", {}).get("loaded_slip_criteria", {})
        identifier = criteria.get("rule_id", RULE_IDS[LEGACY])
        if lane["support"].get("slip_rule_id", identifier) != identifier:
            raise ValueError("Slip detector in geometry disagrees with the physical report")
        method = estimator_from_rule(identifier)
        methods.add(method)
        measured = replay_loads(ticks[mask], loads[mask], threshold, accepted, method)
        original = lane["outcome"]
        safe = False
        if original == "complete":
            if lane["gait_rule_id"] != receipt["gait_rule_id"] or lane["support"]["outcome"] != "complete":
                raise ValueError("Inconsistent original completion provenance")
            p = {k: v[mask] for k, v in physics.items()}
            p.update(accepted_tick=ticks[mask], foot_surface_load=loads[mask])
            act = {k: v[actions["slot"] == i] for k, v in actions.items()}
            center_y = lane.get("lane_world_y_m", 8. * i)
            if not np.isfinite(center_y):
                raise ValueError("Missing physical lane center for the finish replay")
            _verify_finish(lane, p, act, receipt["surface_names"], center_y,
                           expected_rule_id=receipt["gait_rule_id"])
            safe = slip_report_valid(measured, accepted)
        results.append(dict(slot=i, course=lane["course"], rise_m=lane["rise_m"], going_m=lane["going_m"],
                            accepted_ticks=accepted, original_outcome=original, safe_complete=safe, **measured))
    if len(methods) != 1:
        raise ValueError("Expected a single recorded slip estimator for the entire physical panel")
    return dict(run_id=receipt["run_id"], checkpoint_sha256=receipt["checkpoint_sha256"],
                original_gait_rule_id=receipt["gait_rule_id"], safe_gait_rule_id=SAFE_GAIT_RULE_ID,
                slip_criteria=slip_criteria(methods.pop()), receipt=str(path), dataset_sha256=receipt["dataset"]["sha256"], lanes=results)


def verify_safe_archive(path, receipt):
    if receipt.get("gait_rule_id") != SAFE_GAIT_RULE_ID:
        return
    completed = {lane["slot"] for lane in receipt["lanes"] if lane["outcome"] == "complete"}
    if completed:
        independently_safe = {row["slot"] for row in slip_regrade(path)["lanes"] if row["safe_complete"]}
        if completed != independently_safe:
            raise ValueError("Claimed safe completion lacks independently regraded physics evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = slip_regrade(args.receipt)
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
