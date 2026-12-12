# Author: Codex (IIC)
"""Verify and grade paired, full-course fixed-policy entry experiments from sealed traces."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np

from simulation.isaaclab.stair_approach_speed_score import hash_json, require
from simulation.isaaclab.stair_command import OPERATOR_CLOCK_PROTOCOL, operator_clock_command
from simulation.isaaclab.stair_course import HEIGHTS_M, KINDS, TRAIN_GOINGS_M
from simulation.isaaclab.stair_entry_evaluation import ARMS, ENTRY_ARMS, SCORED_ENTRY_ARMS
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_entry_transfer_audit import assess_claim
from simulation.isaaclab.stair_first_contact import classify_first_contact
from simulation.isaaclab.stair_safe_step_archive import first_support_timing, rotate
from simulation.isaaclab.stair_slip import SAFE_GAIT_RULE_ID
from simulation.isaaclab.stair_slip_replay import replay_loads, verify_safe_archive


def load(arm_path):
    source = json.loads((arm_path / "verified.json").read_text())
    path = Path(source["receipt"])
    manifest = json.loads(path.read_text())
    raw = path.parent / manifest["dataset"]["path"]
    require(file_sha256(path) == path.parent.name == source["receipt_sha256"], "Receipt hash mismatch")
    require(file_sha256(raw) == source["dataset_sha256"] == manifest["dataset"]["sha256"], "Raw dataset hash mismatch")
    require(file_sha256(Path(manifest["checkpoint_path"])) == source["checkpoint_sha256"] == manifest["checkpoint_sha256"],
            "Parent checkpoint changed")
    require(len(manifest["lanes"]) == 75 and manifest["status"] == "recorded"
            and manifest["archive_kind"] == "all_started_episodes" and manifest["policy_mode"] == "student_mean"
            and source["optimizer_steps"] == 0 and manifest["behavior_policy_sha256"] == source["actor_sha256"]
            and manifest["seed"] == source["seed"] and manifest["physics_dt_s"] == .002
            and manifest["gait_rule_id"] == SAFE_GAIT_RULE_ID, "Wrong model, trial, or scoring rules")
    verify_safe_archive(path, manifest)
    with np.load(raw, allow_pickle=False) as data:
        def read(prefix, fields):
            return {name: data[f"{prefix}_{name}"] for name in fields.split()}

        actions = read("action", "slot episode_tick accepted_tick terminal_cause command body_history depth_history_sha256")
        if source["arm"] != "fixed":
            actions.update(read("action", "requested_command"))
        if source["arm"] in SCORED_ENTRY_ARMS:
            actions.update(read("action", "entry_phase entry_reason entry_swing_foot entry_toe_clearance_m entry_edge_m entry_center_offset_m entry_yaw_error_rad"))
        if source["arm"] in SCORED_ENTRY_ARMS[1:] and "action_entry_first_tread_front_m" in data.files:
            actions.update(read("action", "entry_first_tread_front_m entry_first_tread_back_m "
                                         "entry_first_tread_target_z_m entry_target_last_optical_tick"))
        actions["raw_action"] = data["action_raw_action"]
        require(np.array_equal(actions["raw_action"], data["action_behavior_mean"]), "Policy actions are not frozen means")
        require(np.array_equal(actions["body_history"][:,69:72], actions["command"]), "Actual actor command mismatch")
        physics = read("physics", "slot accepted_tick torso_pose foot_pose foot_surface_load")
        contacts = read("contact", "slot accepted_tick sensor_id surface_id points")
    return source, manifest, actions, physics, contacts


def lane_data(columns, slot):
    mask = columns["slot"] == slot
    return {key: value[mask] for key, value in columns.items() if key != "slot"}


def alignment(phys, lane, tick):
    state = lane["initial_state"]["torso_pose"] if tick == 0 else phys["torso_pose"][tick - 1]
    w, x, y, z = state[3:]
    yaw = np.degrees(np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))
    return float(state[1] - lane["lane_world_y_m"]), float(yaw)


def grade(arm_path, *, fingerprint_actions=False):
    source, manifest, a, p, c = load(arm_path)
    arm = source["arm"]
    ticks = sorted(set(a["episode_tick"].tolist()))
    requests = {}
    if arm == "fixed":
        for tick in ticks:
            requests[tick] = np.tile(np.asarray(operator_clock_command(tick), dtype=np.float32), (75, 1))
    else:
        from simulation.isaaclab.stair_random_command import RandomSpeedSchedule
        schedule = RandomSpeedSchedule(75, source["seed"], source["rollout"])
        metadata = source["command_experiment"]
        require(metadata["mode"] == arm and metadata["seed"] == source["seed"] and metadata["rollout"] == source["rollout"]
                and np.array_equal(np.asarray(metadata["targets_m_s"], dtype=np.float32), schedule.targets),
                "Archived schedule targets do not match the independent seed replay")
        for tick in ticks:
            requests[tick] = np.array(schedule.requested(tick), dtype=np.float32, copy=True)
    surfaces = manifest["surface_names"]
    links = manifest["terrain_sensor_links"]
    cells = []
    for i, lane in enumerate(manifest["lanes"]):
        require(lane["slot"] == i, "Unexpected slot")
        trial, phys, contact = (lane_data(col, i) for col in (a, p, c))
        action_ticks = trial["episode_tick"]
        require(np.array_equal(action_ticks, np.arange(lane["policy_steps"])*10)
                and trial["accepted_tick"][-1] == lane["accepted_ticks"]
                and trial["terminal_cause"][-1] == lane["outcome"], "Invalid lane clock/terminal")
        protocol = OPERATOR_CLOCK_PROTOCOL if arm == "fixed" else arm
        cfg = lane["course_geometry"]
        require(cfg["command_protocol"] == protocol and cfg["finish_hold_s"] == 1
                and cfg["geometry"]["width_m"] == 1.30 and cfg["geometry"]["step_count"] == 4,
                "Unexpected command source or stair geometry")
        asked = np.stack([requests[t][i] for t in action_ticks])
        given = trial["command"]
        require(np.isfinite(asked).all() and np.isfinite(given).all(), "Nonfinite commands")
        if arm in ("fixed", "random-speed-v1"):
            require(np.array_equal(asked, given), "Raw actor inputs differ from reproducible requested schedule")
        phases, reasons = Counter(), Counter()
        if arm != "fixed":
            require(np.array_equal(trial["requested_command"], asked), "Requested clock history differs between seed replay and raw")
            require(np.array_equal(np.asarray(cfg["speed_targets_m_s"], dtype=np.float32), schedule.targets[i]),
                    "Wrong lane's targets archived")
        if arm in SCORED_ENTRY_ARMS:
            phases.update(v.decode() for v in trial["entry_phase"])
            reasons.update(v.decode() for v in trial["entry_reason"])
            require(dict(phases) == metadata["phase_decisions"][i], "Missing or mislabeled readiness decisions")
        changed = np.any(np.abs(asked-given) > 1.e-6, axis=1)
        moving = asked[:,0] > 1.e-6
        holds = moving & (given[:,0] <= 1.e-6)
        boundaries = np.diff(np.r_[False, holds, False].astype(np.int8))
        hold_lengths = np.flatnonzero(boundaries == -1) - np.flatnonzero(boundaries == 1)
        longest_requested_hold_s = float(hold_lengths.max(initial=0)) * .02
        first = classify_first_contact(lane, surfaces, links, contact["accepted_tick"], contact["sensor_id"],
                                       contact["surface_id"], contact["points"])
        first_tick = first["first_stair_contact_tick"]
        loads = phys["foot_surface_load"]
        support = first_support_timing(lane, phys["accepted_tick"], loads[:,:,surfaces.index("iic_tread_1")], .002)
        slip = replay_loads(phys["accepted_tick"], loads, lane["support"]["support_threshold_n"], lane["accepted_ticks"])
        witness = slip["slip_violation"]
        recorded = lane["support"].get("slip_violation")
        require((witness is None) == (recorded is None) and (not recorded or
                (recorded["accepted_tick"], recorded["foot"]) == (witness["accepted_tick"], witness["foot"])),
                "Loaded-foot slip reconstruction differs")
        config_signature = {key:cfg[key] for key in ("geometry", "collider_geometry", "reward_weights",
                             "loaded_slip_criteria", "horizon_s", "finish_hold_s", "route_checks")}
        before_contact = np.ones(len(action_ticks),dtype=bool) if first_tick is None else action_ticks < first_tick
        first_index = None if first_tick is None else int(np.searchsorted(trial["accepted_tick"],first_tick))
        released = transferred = transfer_foot = transfer_foot_support_tick = None
        edge_at_release = center_at_release = yaw_at_release = None
        actual_release_y_m = actual_release_yaw_deg = None
        phase_at_contact = reason_at_contact = None
        witness_transfer = verdict = None
        if arm in SCORED_ENTRY_ARMS:
            if first_index is not None:
                phase_at_contact = trial["entry_phase"][first_index].decode()
                reason_at_contact = trial["entry_reason"][first_index].decode()
            released_at = action_ticks[np.isin(trial["entry_phase"], [b"step", b"traverse"])]
            transferred_at = action_ticks[trial["entry_phase"] == b"traverse"]
            released = int(released_at[0]) if released_at.size else None
            transferred = int(transferred_at[0]) if transferred_at.size else None
            if released is not None:
                actual_release_y_m, actual_release_yaw_deg = alignment(phys, lane, released)
                index = int(np.searchsorted(action_ticks, released))
                edge_at_release, center_at_release, yaw_at_release = (
                    float(trial[key][index]) for key in ("entry_edge_m", "entry_center_offset_m", "entry_yaw_error_rad"))
                require(np.isfinite([edge_at_release, center_at_release, yaw_at_release]).all(),
                        "First step authorized without a finite edge, center or angle")
            if transferred is not None:
                foot_id = int(trial["entry_swing_foot"][np.flatnonzero(action_ticks == transferred)[0]])
                require(foot_id in (0, 1), "Transfer without an identified swing foot")
                transfer_foot = ("left", "right")[foot_id]
                key = "descent_support_times_s" if lane["course"] == "down" else "ascent_support_times_s"
                verified_s = lane["support"][key][0][foot_id]  # independently checked by first_support_timing
                transfer_foot_support_tick = None if verified_s is None else int(round(verified_s / .002))
                claim_index = int(np.searchsorted(action_ticks, transferred))
                foot_pose = phys["foot_pose"][transferred - 1, foot_id]
                toe_world = foot_pose[:3] + rotate(foot_pose[3:], np.array([.145, 0., -.028]))
                first_top_z = cfg["spawn_floor_z_m"] + (-1 if lane["course"] == "down" else 1) * lane["rise_m"]
                estimated_clearance = float(trial["entry_toe_clearance_m"][claim_index])
                verdict = assess_claim(loads, phys["accepted_tick"], surfaces, foot_id, transferred,
                                       lane["support"]["support_threshold_n"])
                witness_transfer = dict(**verdict,
                    toe_world_xz_m=toe_world[[0, 2]].tolist(), raw_minus_first_top_z_m=float(toe_world[2] - first_top_z),
                    estimated_toe_clearance_m=estimated_clearance if np.isfinite(estimated_clearance) else None,
                    first_tread_interval_x_m=[cfg["geometry"]["start_x_m"],cfg["geometry"]["start_x_m"]+lane["going_m"]],
                    measured_top_load_n={side:{name:float(value) for name,value in zip(surfaces, loads[transferred-1,foot,:,1])
                                             if value>0} for foot,side in enumerate(("left", "right"))},
                    max_same_foot_first_tread_load_n=float(loads[:transferred, foot_id, surfaces.index("iic_tread_1"),1].max()),
                    all_measured_first_tread_support_times_s=lane["support"][key][0],
                    live_edge_at_claim=bool(np.isfinite(trial["entry_edge_m"][claim_index])))
                if "entry_first_tread_front_m" in trial:
                    witness_transfer.update(
                        bounded_front_m=float(trial["entry_first_tread_front_m"][claim_index]),
                        bounded_back_m=float(trial["entry_first_tread_back_m"][claim_index]),
                        matched_optical_age_s=(transferred-float(trial["entry_target_last_optical_tick"][claim_index]))*.002,
                        measured_body_relative_target_z_m=float(trial["entry_first_tread_target_z_m"][claim_index]))
        post_support_steps = 0 if support["tick"] is None else int((action_ticks >= support["tick"]).sum())
        first_reason_after_support = None
        if arm in SCORED_ENTRY_ARMS and post_support_steps:
            first_reason_after_support = trial["entry_reason"][np.searchsorted(action_ticks, support["tick"])].decode()
        premature_transfer = transferred is not None and (transfer_foot_support_tick is None or transferred < transfer_foot_support_tick)
        lateral_m = yaw_deg = None
        if first_tick is not None:
            lateral_m, yaw_deg = alignment(phys, lane, first_tick - 1)
        moving_edits = int((moving[1:] & moving[:-1] & (np.abs(np.diff(asked[:,0])) > 1.e-6)).sum())
        cells.append(dict(arm=arm, slot=i, course=lane["course"], rise_m=lane["rise_m"], going_m=lane["going_m"],
            step_authorized_tick=released, release_edge_m=edge_at_release, release_center_m=center_at_release,
            actual_release_y_m=actual_release_y_m, actual_release_yaw_deg=actual_release_yaw_deg,
            release_yaw_rad=yaw_at_release, traverse_authorized_tick=transferred, traverse_foot=transfer_foot,
            traverse_foot_first_support_tick=transfer_foot_support_tick,
            transfer_evidence=json.dumps(witness_transfer, sort_keys=True, allow_nan=False) if witness_transfer else "",
            traverse_before_verified_first_support=premature_transfer,
            transfer_status=verdict["status"] if verdict else None,
            reached_before_entry_authorized=bool(arm in SCORED_ENTRY_ARMS and first_tick is not None and (released is None or first_tick<released)),
            entry_phase_at_contact=phase_at_contact, entry_reason_at_contact=reason_at_contact,
            first_contact_tick=first_tick, first_stair_observed=bool(first["first_stair_contact_observed"]),
            first_collision=bool(first["collision_on_first_stair_contact"]),
            first_surfaces="|".join(first["first_stair_surfaces"]), skips_first=bool(first["first_stair_contact_later_treads_only"]),
            stable_first_support=bool(support["tick"] is not None and not first["first_stair_contact_later_treads_only"]),
            first_support_tick=support["tick"], decisions_after_first_support=post_support_steps,
            first_reason_after_support=first_reason_after_support, support_foot="|".join(support["feet"]),
            safe_complete=lane["outcome"]=="complete", outcome=lane["outcome"], terminal_tick=lane["accepted_ticks"],
            slip_foot=witness["foot"] if witness else None, slip_tick=witness["accepted_tick"] if witness else None,
            reward=lane["reward"], policy_steps=len(action_ticks), requested_forward_steps=int(moving.sum()),
            longest_requested_hold_s=longest_requested_hold_s, held_forward_steps=int(holds.sum()), modified_command_steps=int(changed.sum()),
            modified_precontact_steps=int((before_contact & changed).sum()),
            entry_phases=json.dumps(phases, sort_keys=True), entry_reasons=json.dumps(reasons, sort_keys=True),
            within_burst_request_changes=moving_edits, precontact_lateral_m=lateral_m, precontact_yaw_deg=yaw_deg,
            requested_vx_peak=float(asked[:,0].max()), actor_vx_peak=float(given[:,0].max()),
            requested_vx_at_contact=None if first_index is None else float(asked[first_index,0]),
            actor_vx_at_contact=None if first_index is None else float(given[first_index,0]),
            max_advance_m=float(phys["torso_pose"][:,0].max() - lane["initial_state"]["torso_pose"][0]),
            initial_physics_sha256=hash_json(lane["initial_state"]), config_sha256=hash_json(config_signature),
            initial_body_sha256=hash_json(trial["body_history"][0].tolist()),
            initial_depth_sha256=trial["depth_history_sha256"][0].tobytes().hex()))
        if fingerprint_actions:
            cells[-1]["applied_command_stream_sha256"] = sha256(np.ascontiguousarray(given).tobytes()).hexdigest()
            cells[-1]["joint_action_stream_sha256"] = sha256(np.ascontiguousarray(trial["raw_action"]).tobytes()).hexdigest()
    require({(r["course"],r["rise_m"],r["going_m"]) for r in cells} == set(product(KINDS,HEIGHTS_M,TRAIN_GOINGS_M)),
            "Incomplete geometry panel")
    return cells, source


def counts(rows):
    n = len(rows)
    first = sum(r["first_stair_observed"] for r in rows)
    hits = sum(r["first_collision"] for r in rows)
    deadline_returns = [r["reward"] for r in rows if r["outcome"] == "deadline"]
    hazard_returns = [r["reward"] for r in rows if r["outcome"] not in ("deadline", "complete")]
    phase_counts, reason_counts = Counter(), Counter()
    for r in rows:
        phase_counts.update(json.loads(r["entry_phases"]))
        reason_counts.update(json.loads(r["entry_reasons"]))
    contact_after_release = [r for r in rows if r["step_authorized_tick"] is not None and r["first_stair_observed"]
                             and r["step_authorized_tick"] < r["first_contact_tick"]]
    drift = {}
    for before, after in (("actual_release_y_m", "precontact_lateral_m"), ("actual_release_yaw_deg", "precontact_yaw_deg")):
        start = np.array([abs(r[before]) for r in contact_after_release])
        end = np.array([abs(r[after]) for r in contact_after_release])
        drift[after] = dict(n=len(end), greater_abs_at_contact=int((end>start).sum()),
                            release_abs_median_p90=np.quantile(start,[.5,.9]).tolist() if len(start) else None,
                            precontact_abs_median_p90=np.quantile(end,[.5,.9]).tolist() if len(end) else None,
                            abs_increase_median_p90=np.quantile(end-start,[.5,.9]).tolist() if len(end) else None)
    return dict(attempts=n, alignment_after_first_step_authorized=drift, phases=dict(phase_counts),
        reasons=dict(reason_counts), observed_first_stair=first, first_collisions=hits, first_collision_per_attempt=hits/n,
        first_collision_per_observed=hits/first if first else None, stable_first_support=sum(r["stable_first_support"] for r in rows),
        safe_complete=sum(r["safe_complete"] for r in rows), outcomes=dict(Counter(r["outcome"] for r in rows)),
        first_collision_entry_reasons=dict(Counter(r["entry_reason_at_contact"] for r in rows
                                           if r["first_collision"] and r["entry_reason_at_contact"] is not None)),
        any_slip=sum(r["slip_foot"] is not None for r in rows),
        lanes_commands_modified_before_first=sum(r["modified_precontact_steps"]>0 for r in rows),
        lanes_ever_held=sum(r["held_forward_steps"]>0 for r in rows),
        lanes_requested_forward_held_continuously_one_second=sum(r["longest_requested_hold_s"]>=1. for r in rows),
        lanes_step_authorized=sum(r["step_authorized_tick"] is not None for r in rows),
        transfer_actually_on_first_tread_at_claim=sum(r["transfer_status"] == "verified_current" for r in rows),
        transfer_after_previously_supported_first_tread_left=sum(r["transfer_status"] == "late_after_first_foot_left" for r in rows),
        transfer_without_same_foot_window_by_claim=sum(r["transfer_status"] == "unverified_same_foot" for r in rows),
        lanes_traverse_authorized=sum(r["traverse_authorized_tick"] is not None for r in rows),
        traverse_after_verified_same_foot_support=sum(r["traverse_authorized_tick"] is not None
                                              and not r["traverse_before_verified_first_support"] for r in rows),
        ended_without_traverse_authorization=sum(r["arm"] in SCORED_ENTRY_ARMS and r["traverse_authorized_tick"] is None for r in rows),
        verified_support_without_transfer=sum(r["arm"] in SCORED_ENTRY_ARMS and r["stable_first_support"]
                                             and r["traverse_authorized_tick"] is None for r in rows),
        missed_support_with_three_following_decisions=sum(r["arm"] in SCORED_ENTRY_ARMS and r["stable_first_support"]
                                             and r["traverse_authorized_tick"] is None and r["decisions_after_first_support"]>=3 for r in rows),
        traverse_before_verified_first_support=sum(r["traverse_before_verified_first_support"] for r in rows),
        reached_before_entry_authorized=sum(r["reached_before_entry_authorized"] for r in rows),
        lanes_within_burst_request_changed=sum(r["within_burst_request_changes"]>0 for r in rows),
        median_abs_precontact_lateral_m=median(abs(r["precontact_lateral_m"]) for r in rows if r["first_stair_observed"]) if first else None,
        median_abs_precontact_yaw_deg=median(abs(r["precontact_yaw_deg"]) for r in rows if r["first_stair_observed"]) if first else None,
        median_deadline_return=median(deadline_returns) if deadline_returns else None,
        median_other_failure_return=median(hazard_returns) if hazard_returns else None,
        median_max_advance_m=median(r["max_advance_m"] for r in rows), median_return=median(r["reward"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--with-v2", action="store_true", help="Score the fourth paired arm into a separate output directory")
    parser.add_argument("--with-v3", action="store_true", help="Include both bounded v2 and optically descending v3 arms")
    args = parser.parse_args()
    panel = (*ARMS, *ENTRY_ARMS[1:]) if args.with_v3 else (*ARMS, ENTRY_ARMS[1]) if args.with_v2 else ARMS
    arms, metadata = {}, {}
    for arm in panel:
        arms[arm], metadata[arm] = grade(args.run / arm, fingerprint_actions=args.with_v3)
    reference = metadata[ARMS[0]]
    for arm in panel:
        require(all(metadata[arm][k] == reference[k] for k in ("seed", "rollout", "update", "checkpoint_sha256", "actor_sha256")),
                "Unpaired model or seed")
    pairwise = []
    comparisons = list(zip(panel, panel[1:]))
    for mode in panel[len(ARMS):]:
        comparisons.append(("random-speed-v1", mode))
    for earlier, later in comparisons:
        paired = list(zip(arms[earlier], arms[later], strict=True))
        require(all(all(a[k] == b[k] for k in ("slot", "initial_physics_sha256", "config_sha256", "initial_body_sha256"))
                    for a, b in paired), "Starting body, pose or scoring config differed")
        both = [(a,b) for a, b in paired if a["first_stair_observed"] and b["first_stair_observed"]]
        alignment_common = {}
        for key in ("precontact_yaw_deg", "precontact_lateral_m"):
            left = np.abs([x[key] for x, _ in both])
            right = np.abs([y[key] for _, y in both])
            alignment_common[key] = dict(earlier_median=float(np.median(left)) if left.size else None,
                                         later_median=float(np.median(right)) if right.size else None,
                                         reduced_abs_count=int((right < left).sum()))
        pairwise.append(dict(earlier=earlier, later=later, physically_matched=len(paired),
            precontact_alignment_among_both_reached=alignment_common,
            same_initial_depth=sum(a["initial_depth_sha256"]==b["initial_depth_sha256"] for a, b in paired),
            both_reached=len(both), avoided_first_collision=sum(a["first_collision"] and not b["first_collision"] for a, b in both),
            new_first_collision=sum(not a["first_collision"] and b["first_collision"] for a, b in both),
            gained_first_support=sum(not a["stable_first_support"] and b["stable_first_support"] for a, b in paired),
            lost_first_support=sum(a["stable_first_support"] and not b["stable_first_support"] for a, b in paired)))
        if later == ENTRY_ARMS[-1]:
            scope = {}
            for kind in KINDS:
                group = [(a,b) for a,b in paired if a["course"] == kind]
                common = [(a,b) for a,b in group if a["first_stair_observed"] and b["first_stair_observed"]]
                scope[kind] = dict(
                    pairs=len(group), both_reached=len(common),
                    identical_command_history=sum(a["applied_command_stream_sha256"]==b["applied_command_stream_sha256"] for a,b in group),
                    identical_29_joint_decisions=sum(a["joint_action_stream_sha256"]==b["joint_action_stream_sha256"] for a,b in group),
                    avoided_first_collision=sum(a["first_collision"] and not b["first_collision"] for a,b in common),
                    new_first_collision=sum(not a["first_collision"] and b["first_collision"] for a,b in common),
                    gained_verified_first_transfer=sum(a["transfer_status"]!="verified_current" and b["transfer_status"]=="verified_current" for a,b in group),
                    lost_verified_first_transfer=sum(a["transfer_status"]=="verified_current" and b["transfer_status"]!="verified_current" for a,b in group),
                    gained_stable_support=sum(not a["stable_first_support"] and b["stable_first_support"] for a,b in group),
                    lost_stable_support=sum(a["stable_first_support"] and not b["stable_first_support"] for a,b in group))
            pairwise[-1]["matched_by_course"] = scope
    args.output.mkdir(parents=True,exist_ok=True)
    table = args.output / "conditions.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=arms[ARMS[0]][0],lineterminator="\n")
        writer.writeheader()
        for rows in arms.values():
            writer.writerows(rows)
    summary = dict(conditions_sha256=file_sha256(table), sources=metadata, matched=pairwise,
        by_arm={arm:dict(overall=counts(rows),by_course={k:counts([r for r in rows if r["course"]==k]) for k in KINDS},
                     by_height={str(h):counts([r for r in rows if r["rise_m"]==h]) for h in HEIGHTS_M}) for arm,rows in arms.items()})
    (args.output / "comparison.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
