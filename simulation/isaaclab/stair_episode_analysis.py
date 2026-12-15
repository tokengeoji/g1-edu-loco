# Author: Codex (IIC)
"""Analyze accepted physics and rejected commands separately for each archived Isaac trial."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3
import time

import numpy as np

from simulation.isaaclab.stair_course import GAIT_RULE_ID, HEIGHTS_M, HOLD_STEPS, KINDS, MAX_SUPPORT_SLIP, MIN_UPRIGHT, SUPPORT_STEPS, strict_course_report_valid


ANALYSIS_VERSION = 5
SCHEMA_VERSION = 3
CONDITION_REPEAT_CASES = Path("reliability/condition-repeats/cases")
PHYSICS = ("accepted_tick", "action_tick", "ascent_levels", "descent_levels", "torso_pose", "torso_vel", "foot_pose",
           "foot_surface_load", "forbidden_normal_n", "route_exit", "nonfoot_upward_load_by_link", "q", "dq", "torque", "requested_torque", "applied_torque")
ACTIONS = ("episode_tick", "accepted_tick", "command", "applied_target", "reward_terms", "reward_term_present",
           "interval_complete", "terminal_cause")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_bytes())


def atomic_json(path, obj):
    temporary = path.with_suffix(".new")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def feet_relative_xy(foot_pose, torso_pose, center_y, riser_x):
    offset = foot_pose[:2] - torso_pose[:2]
    qw, qx, qy, qz = torso_pose[3:]
    heading = np.array([1. - 2. * (qy*qy + qz*qz), 2. * (qx*qy + qw*qz)])
    horizontal = float(np.linalg.norm(heading))
    in_heading = None if horizontal < 1e-9 else [
        float(offset @ heading / horizontal), float(offset @ np.array([-heading[1], heading[0]]) / horizontal),
    ]
    return dict(
        foot_minus_torso_xy_m=offset.tolist(), foot_xy_from_torso_in_heading_frame_m=in_heading,
        foot_x_from_riser_m=None if riser_x is None else float(foot_pose[0] - riser_x),
        torso_x_from_riser_m=None if riser_x is None else float(torso_pose[0] - riser_x),
        foot_y_from_centerline_m=float(foot_pose[1] - center_y),
        torso_y_from_centerline_m=float(torso_pose[1] - center_y),
    )


def measured_footstrike(lane, physics, actions, mask, joints, time_step, center_y, riser_x):
    """Capture actual lead limb(s); absence of a contact is a measured result."""
    ix = np.flatnonzero(mask.any(axis=1))
    if not len(ix):
        return None
    first = int(ix[0])
    result = dict(
        contact_tick=int(physics["accepted_tick"][first]), contact_time_s=round(float(physics["accepted_tick"][first]) * time_step, 6),
        event="first_positive_top_load", coordinate_reference="measured foot and torso link origins", feet={},
    )
    for foot in np.flatnonzero(mask[first]):
        side = ("left", "right")[foot]
        axis = joints.index(side + "_ankle_pitch_joint")
        values = {}
        for offset in (0, round(.04 / time_step)):
            k = first + offset
            field = f"t_plus_{round(1000 * offset * time_step)}ms"
            if k >= len(mask):
                values[field] = None
                continue
            t = physics["action_tick"][k]
            a = np.searchsorted(actions["episode_tick"], t)
            if a == len(actions["episode_tick"]) or actions["episode_tick"][a] != t:
                raise ValueError("Accepted physics lacks its exact policy decision")
            values[field] = {
                "accepted_tick": int(physics["accepted_tick"][k]), "action_tick": int(t),
                "ankle_pitch_target_rad": float(actions["applied_target"][a, axis]),
                "ankle_pitch_rad": float(physics["q"][k, axis]),
                "ankle_pitch_speed_rad_s": float(physics["dq"][k, axis]),
                "ankle_pitch_requested_nm": float(physics["requested_torque"][k, axis]),
                "ankle_pitch_applied_nm": float(physics["applied_torque"][k, axis]),
                "first_tread_load_n": float(lane[k, foot]),
            }
            if "foot_pose" in physics:
                values[field].update(feet_relative_xy(physics["foot_pose"][k, foot], physics["torso_pose"][k], center_y, riser_x))
        result["feet"][side] = values
    return result


def measured_course_checks(geom, pose, center_y, floor_load, foot_pose=None):
    """Replay the tracker’s torso, ankle-link and floor boundary checks on an accepted tick."""
    center_y = float(center_y)
    start = geom.get("approach_start_x_m", geom.get("upper_start_x_m"))
    end, width = geom.get("landing_end_x_m"), geom.get("width_m")

    def position_checks(point):
        x, lateral = float(point[0]), float(point[1]) - center_y
        margins = dict(rear=None if start is None else x - start, far=None if end is None else end - x,
                       side=None if width is None else width / 2 - abs(lateral))
        checks = dict(rear_boundary=None if start is None else x < start,
                      far_boundary=None if end is None else x > end,
                      side_boundary=None if width is None else abs(lateral) >= width / 2)
        return dict(x_m=x, y_from_centerline_m=lateral, margins_m=margins, checks=checks)

    torso = position_checks(pose)
    flags = dict(torso["checks"], loaded_floor_top=None if floor_load is None else bool(np.any(floor_load)))
    feet = {}
    for index, side in enumerate(("left", "right")):
        foot = feet[side] = None if foot_pose is None else position_checks(foot_pose[index])
        for boundary in torso["checks"]:
            flags[f"{side}_foot_{boundary}"] = None if foot is None else foot["checks"][boundary]
    return dict(failed_checks=[name for name, value in flags.items() if value], checks=flags,
                torso_x_m=torso["x_m"], torso_y_from_centerline_m=torso["y_from_centerline_m"],
                margins_m=torso["margins_m"], feet=feet,
                floor_top_load_n=None if floor_load is None else floor_load.tolist())


def measured_guard(rejection, physics, actions, joints):
    if not rejection:
        return None
    fields = dict(q_rad="q", dq_rad_s="dq", measured_torque_nm="torque",
                  requested_torque_nm="requested_torque", applied_torque_nm="applied_torque")
    candidate = rejection.get("candidate") or {}
    rejected_tick = rejection.get("candidate_tick")
    decisions = actions.get("episode_tick", np.empty(0, dtype=int))
    last_decision = int(np.searchsorted(decisions, rejected_tick, side="left") - 1) if rejected_tick is not None else -1
    axes = []
    for violation in rejection.get("violations", []):
        name = violation.get("joint")
        entry = {"violation": violation}
        if name in joints:
            axis = joints.index(name)
            entry["last_accepted"] = {label: float(physics[key][-1, axis]) for label, key in fields.items()
                                      if key in physics and len(physics[key])}
            row = {key: candidate[key] for key in ("q", "dq", "torque") if key in candidate}
            row.update({key: rejection[key] for key in ("requested_torque", "applied_torque") if key in rejection})
            entry["rejected_candidate"] = {label: row[key][axis] for label, key in fields.items() if key in row}
            if last_decision >= 0 and "applied_target" in actions:
                entry["rejected_candidate"]["applied_target_rad"] = float(actions["applied_target"][last_decision, axis])
        axes.append(entry)
    return dict(candidate_tick=rejected_tick, accepted_tick=rejection.get("accepted_tick"),
                action_tick=int(decisions[last_decision]) if last_decision >= 0 else None,
                axes=axes, restoration_max_abs_error=rejection.get("restoration_max_abs_error"))


def measured_reward(report, actions, names):
    values = actions.get("reward_terms")
    present = actions.get("reward_term_present")
    if not names or values is None or present is None or values.shape != present.shape:
        return report.get("reward"), report.get("reward_terms"), "episode_report" if "reward" in report else None
    totals = {name: float(values[:, i][present[:, i]].sum()) for i, name in enumerate(names) if present[:, i].any()}
    complete = actions.get("interval_complete", np.ones(len(values), dtype=bool)).all()
    return sum(totals.values()), totals, "all_action_intervals" if complete else "available_completed_intervals"


def _supports_from_physics(course, geometry, surfaces, loads, pose, center_y, threshold):
    """Recompute alternating supports and plateau traversal from measured load/slip."""
    steps = int(geometry["step_count"])
    force = loads[..., 1].transpose(0, 2, 1)
    weighted_slip = loads[..., 2].transpose(0, 2, 1)

    def qualifies(normal, speed_force):
        speed = np.divide(speed_force, normal, out=np.zeros_like(normal), where=normal > 0)
        return (normal >= threshold) & (speed <= MAX_SUPPORT_SLIP)

    def flight_eligibility(prefix):
        indices = [surfaces.index(f"{prefix}{step + 1}") for step in range(steps)]
        return qualifies(force[:, indices], weighted_slip[:, indices])

    def ordered_step(eligible, settled, consecutive, tick):
        follow = (settled[:-1, ::-1] > 0) & (settled[:-1, ::-1] < tick)
        eligible = eligible.copy()
        eligible[1:] &= follow
        consecutive[:] = np.where(eligible, consecutive + 1, 0)
        settled[(settled == 0) & (consecutive >= SUPPORT_STEPS)] = tick

    climbing = course != "down"
    descending = course != "up"
    combined = course == "continuous"
    up = flight_eligibility("iic_tread_") if climbing else None
    down = flight_eligibility("iic_down_tread_" if combined else "iic_tread_") if descending else None
    up_steps, down_steps = (np.zeros((steps, 2), dtype=int) for _ in range(2))
    up_consecutive, down_consecutive = np.zeros_like(up_steps), np.zeros_like(down_steps)
    plateau_consecutive = np.zeros(2, dtype=int)
    plateau_tick = crossing_tick = 0
    if combined:
        upper = surfaces.index("iic_upper_platform")
        plateau = qualifies(force[:, upper], weighted_slip[:, upper])
    for row in range(len(pose)):
        tick = row + 1
        prior_upper, prior_up = plateau_tick != 0, bool(up_steps.any(axis=1).all())
        if climbing and not crossing_tick:
            ordered_step(up[row], up_steps, up_consecutive, tick)
        if combined and prior_up and not crossing_tick:
            plateau_consecutive = np.where(plateau[row], plateau_consecutive + 1, 0)
            if not plateau_tick and (plateau_consecutive >= SUPPORT_STEPS).any():
                plateau_tick = tick
            if (prior_upper and up_steps.any(axis=1).all() and pose[row, 0] >= geometry["descent_start_x_m"]
                    and abs(pose[row, 1] - center_y) < geometry["width_m"] / 2):
                crossing_tick = tick
        if descending and (not combined or (prior_upper and prior_up)):
            ordered_step(down[row], down_steps, down_consecutive, tick)
    return dict(ascent_support_ticks=up_steps.tolist() if climbing else [],
                descent_support_ticks=down_steps.tolist() if descending else [],
                qualified_ascent_levels=int(up_steps.any(axis=1).sum()),
                qualified_descent_levels=int(down_steps.any(axis=1).sum()),
                upper_support_tick=plateau_tick or None, upper_crossing_tick=crossing_tick or None)


def analyze_episode(report, physics, actions, surfaces, joints):
    course = report["course"]
    support = report.get("support") or {}
    geom = report.get("course_geometry", {}).get("geometry", {})
    rejection = report.get("rejected_candidate") or (report.get("failure_diagnostics") or {}).get("rejected_candidate") or {}
    dt = float(report.get("physics_dt_s", .002))
    ticks = physics.get("accepted_tick", np.empty(0, dtype=int))
    reward, reward_terms, reward_source = measured_reward(report, actions, report.get("reward_names"))
    result = dict(slot=report["slot"], course=course, rise_m=report["rise_m"], going_m=report["course_geometry"]["geometry"]["going_m"], outcome=report["outcome"],
                  accepted_ticks=len(ticks), reason_tick=rejection.get("candidate_tick", int(ticks[-1]) if len(ticks) else None),
                  violations=rejection.get("violations", []), behavior_provenance=report.get("behavior_provenance"),
                  ascent_levels=support.get("ascent_levels"), descent_levels=support.get("descent_levels"),
                  plateau_support_s=support.get("upper_support_s"), plateau_crossing_s=support.get("upper_crossed_s"),
                  first_landing_zone_s=support.get("landing_first_reached_s"), hold_s=support.get("stopped_s"),
                  qualified_ascent_s=support.get("ascent_support_times_s"),
                  qualified_descent_s=support.get("descent_support_times_s"), gait_violation=support.get("gait_violation"),
                  guard_checks=measured_guard(rejection, physics, actions, joints),
                  reward=reward, reward_terms=reward_terms, reward_source=reward_source)
    if result["outcome"] == "complete" and report.get("archive_status", "recorded") != "recorded":
        result.update(outcome="censored", source_reported_outcome="complete",
                      finish_evidence=dict(verified=False, reason="rollout archive was not sealed as recorded"))
    if not len(ticks):
        if result["outcome"] == "complete":
            raise ValueError("Completion has no accepted physics telemetry")
        result["accepted_physics_available"] = False
        return result
    if not np.array_equal(ticks, np.arange(1, len(ticks) + 1)):
        raise ValueError("Accepted interval gap or duplicated physical tick")
    if report.get("accepted_ticks") is not None and len(ticks) != report["accepted_ticks"]:
        raise ValueError("Recorded physics does not reach the reported terminal")
    total_force = physics["foot_surface_load"]
    top = total_force[..., 1]
    # Previous trace manifests used spawn_course's eight-metre lane spacing.
    center_y = float(report.get("lane_world_y_m", 8. * report["slot"]))
    load_key = "iic_tread_1"
    if load_key not in surfaces and course == "down":
        load_key = "iic_down_tread_1"
    for name in (load_key, "iic_down_tread_1") if course == "continuous" else (load_key,):
        if name in surfaces:
            forces = top[:, :, surfaces.index(name)]
            riser_x = geom.get("descent_start_x_m") if name == "iic_down_tread_1" and course == "continuous" else geom.get("start_x_m")
            result.setdefault("touchdowns", {})[name] = measured_footstrike(
                forces, physics, actions, forces > 0., joints, dt, center_y, riser_x)
    pose, velocity = physics["torso_pose"], physics["torso_vel"]
    y0 = float(report["initial_state"]["root"][1])
    threshold = support.get("support_threshold_n")
    result.update(accepted_physics_available=True, elapsed_s=round(float(ticks[-1]) * dt, 6),
                  max_lateral_from_reset_m=float(np.max(np.abs(pose[:, 1] - y0))),
                  terminal_lateral_from_reset_m=float(pose[-1, 1] - y0), terminal_x_m=float(pose[-1, 0]),
                  terminal_torso_z_m=float(pose[-1, 2]), terminal_torso_speed_m_s=float(np.linalg.norm(velocity[-1, :3])),
                  max_upward_nonfoot_n=float(np.max(physics["nonfoot_upward_load_by_link"].sum(axis=1))),
                  peak_top_load_n_per_foot=top.sum(axis=2).max(axis=0).tolist())
    if result["outcome"] == "course_exit":
        floor = top[-1, :, surfaces.index("iic_floor")] if "iic_floor" in surfaces else None
        feet = physics["foot_pose"][-1] if "foot_pose" in physics else None
        result["course_exit_checks"] = measured_course_checks(geom, pose[-1], center_y, floor, feet)
    if "width_m" in geom:
        result["terminal_lateral_margin_from_reset_m"] = geom["width_m"] / 2 - abs(result["terminal_lateral_from_reset_m"])
        result["terminal_lateral_from_centerline_m"] = float(pose[-1, 1] - center_y)
        result["terminal_lateral_margin_from_centerline_m"] = geom["width_m"] / 2 - abs(result["terminal_lateral_from_centerline_m"])
    if result["outcome"] == "complete":
        result["finish_evidence"] = _verify_finish(report, physics, actions, surfaces, center_y)
    return result


def _verify_finish(report, physics, actions, surfaces, center_y, *, expected_rule_id=GAIT_RULE_ID):
    support = report["support"]
    geom = report["course_geometry"]["geometry"]
    ticks = physics["accepted_tick"]
    dt = float(report.get("physics_dt_s", .002))
    threshold = support.get("support_threshold_n")
    if (dt != .002 or len(ticks) < HOLD_STEPS or threshold is None or threshold <= 0.
            or not strict_course_report_valid(support, expected_rule_id=expected_rule_id)
            or support.get("gait_checked_ticks") != len(ticks) or support.get("gait_violation") is not None
            or support["stopped_s"] != HOLD_STEPS * dt
            or report.get("terminal_cause", "complete") != "complete" or report.get("batch_cut")
            or report.get("rejected_candidate") or report.get("guard_rejected") or report.get("failure_diagnostics")
            or report.get("stream_rows", {}).get("rejected", 0)):
        raise ValueError("Completion lacks a valid gait-checked, unrejected terminal and 500 accepted hold ticks")
    tail = slice(-HOLD_STEPS, None)
    pose = physics["torso_pose"]
    load = physics["foot_surface_load"]
    from simulation.isaaclab.stair_slip import SAFE_GAIT_RULE_ID, slip_report_valid
    if expected_rule_id == SAFE_GAIT_RULE_ID:
        from simulation.isaaclab.stair_slip_replay import replay_loads
        from simulation.isaaclab.stair_contact_motion import estimator_from_rule
        rule = report["course_geometry"]["loaded_slip_criteria"]["rule_id"]
        if rule != support.get("slip_rule_id"):
            raise ValueError("Slip estimator differs between geometry and physical report")
        measured_slip = replay_loads(ticks, load, threshold, support["accepted_steps"], estimator_from_rule(rule))
        if not slip_report_valid(measured_slip, support["accepted_steps"]):
            raise ValueError("Completion has independently measured loaded-foot slip")
    final_position = pose[tail, :3]
    x, lane_y, z = final_position.T
    lane_y = lane_y - center_y
    upright = 1. - 2. * np.square(pose[tail, 4:6]).sum(axis=1)
    landing_clearance = z - geom["landing_z_m"]
    start = geom.get("approach_start_x_m", geom.get("upper_start_x_m"))
    all_upright = 1. - 2. * np.square(pose[:, 4:6]).sum(axis=1)
    positions = np.concatenate((pose[:, None, :2], physics["foot_pose"][:, :, :2]), axis=1)
    inside = ((positions[..., 0] >= start) & (positions[..., 0] <= geom["landing_end_x_m"])
              & (np.abs(positions[..., 1] - center_y) < geom["width_m"] / 2))
    if not ((physics["forbidden_normal_n"] == 0.).all() and not physics["route_exit"].any()
            and (all_upright >= MIN_UPRIGHT).all() and inside.all()):
        raise ValueError("Completion has a terrain strike, route departure or unbalanced pose")
    geometric = ((x >= max(start, geom["finish_x_m"])).all() and (x <= geom["landing_end_x_m"]).all()
                 and (np.abs(lane_y) < geom["width_m"]/2).all()
                 and (upright > .8).all() and (z > geom["landing_z_m"] + .5).all())
    decision_ticks = physics["action_tick"][tail]
    ids = np.searchsorted(actions["episode_tick"], decision_ticks)
    if ((ids >= len(actions["episode_tick"])).any()
            or not np.array_equal(actions["episode_tick"][ids], decision_ticks)):
        raise ValueError("Arrival actions do not match the physics clock")
    final_load = load[tail, :, surfaces.index("iic_landing"), 1].min(axis=0)
    max_speed = float(np.linalg.norm(physics["torso_vel"][tail, :3], axis=1).max())
    nonfoot_load = physics["nonfoot_upward_load_by_link"].sum(axis=1)
    max_nonfoot = float(nonfoot_load[tail].max())
    zero_command = bool(not np.any(actions["command"][ids]))
    no_floor_load = not bool(load[:, :, surfaces.index("iic_floor"), 1].any())
    foot_only = max_nonfoot < threshold
    forward_dot = 1. - 2. * np.square(pose[:, 5:7]).sum(axis=1)
    backward = (forward_dot < 0.) & (physics["torso_vel"][:, 0] > 0.)
    window = np.ones(SUPPORT_STEPS, dtype=int)
    sustained_gait_fault = any(bool((np.convolve(test, window, mode="valid") == SUPPORT_STEPS).any())
                               for test in (nonfoot_load >= threshold, backward))

    order = _supports_from_physics(report["course"], geom, surfaces, load, pose, center_y, threshold)
    expected_up = int(geom["step_count"]) if report["course"] != "down" else 0
    expected_down = int(geom["step_count"]) if report["course"] != "up" else 0
    is_continuous = report["course"] == "continuous"
    order_matches = (order["qualified_ascent_levels"] == expected_up == support["ascent_levels"]
                     and order["qualified_descent_levels"] == expected_down == support["descent_levels"])
    for computed, key in ((order["ascent_support_ticks"], "ascent_support_times_s"),
                          (order["descent_support_ticks"], "descent_support_times_s")):
        measured = [[tick * dt if tick else None for tick in step] for step in computed]
        order_matches &= measured == support[key]
    for computed, key in ((order["upper_support_tick"], "upper_support_s"),
                          (order["upper_crossing_tick"], "upper_crossed_s")):
        order_matches &= (computed * dt if computed else None) == support[key]
    if is_continuous:
        order_matches &= bool(order["upper_support_tick"] and order["upper_crossing_tick"])
    if not (geometric and zero_command and (final_load >= threshold).all() and no_floor_load
            and max_speed <= .1 and foot_only and order_matches and not sustained_gait_fault):
        raise ValueError(f"Recorded completion fails independent hold/ordered support audit: "
                         f"geometry={geometric}, foot_only={foot_only}, ordered_support={order_matches}")
    return dict(
        verified=True, accepted_intervals=HOLD_STEPS, first_tick=int(ticks[tail][0]), last_tick=int(ticks[-1]),
        min_upright=float(upright.min()), min_final_x_m=float(x.min()), max_final_x_m=float(x.max()),
        min_torso_clearance_above_landing_m=float(landing_clearance.min()),
        min_lateral_boundary_margin_m=float(geom["width_m"]/2 - np.abs(lane_y).max()),
        min_landing_force_n=final_load.tolist(), max_speed_m_s=max_speed, max_nonfoot_n=max_nonfoot,
        threshold_n=threshold, zero_command=zero_command, geometry_passed=bool(geometric),
        foot_only=bool(foot_only), no_loaded_floor_top=no_floor_load,
        no_sustained_gait_fault=not sustained_gait_fault, ordered_support=order,
    )


def read_legacy_episode(receipt, joints):
    report = load_json(receipt)
    streams = {}
    for name in ("positive_prefix", "failure_diagnostics"):
        ref = report.get(name)
        if ref is None:
            continue
        fp = receipt.parent / ref["path"]
        if digest(fp) != ref["sha256"]:
            raise ValueError(f"Trace checksum mismatch: {fp}")
        with np.load(fp, allow_pickle=False) as data:
            for key in (*("physics_" + k for k in PHYSICS), *ACTIONS):
                if key in data:
                    streams.setdefault(key, []).append(data[key])
    combined = {k: np.concatenate(v) for k, v in streams.items()}
    # A policy interval spanning the support event is intentionally present in both streams.
    _, index = np.unique(combined["episode_tick"], return_index=True)
    actions = {k: combined[k][index] for k in ACTIONS if k in combined and len(combined[k]) == len(combined["episode_tick"])}
    physics = {k: combined["physics_" + k] for k in PHYSICS if "physics_" + k in combined}
    return report, analyze_episode(report, physics, actions, report["surface_names"], joints)


def read_shard(receipt, joints):
    ref = load_json(receipt)
    joints = ref.get("physics_joint_order") or joints
    dataset = ref["dataset"]
    fp = receipt.parent / dataset["path"]
    if digest(fp) != dataset["sha256"]:
        raise ValueError(f"All-lane data checksum mismatch: {fp}")
    with np.load(fp, allow_pickle=False) as data:
        pa = {k: data["physics_" + k] for k in PHYSICS if "physics_" + k in data}
        aa = {k: data["action_" + k] for k in ACTIONS if "action_" + k in data}
        pslots = data["physics_slot"] if "physics_slot" in data else np.empty(0)
        aslots = data["action_slot"] if "action_slot" in data else np.empty(0)
        for lane in ref["lanes"]:
            masks = pslots == lane["slot"], aslots == lane["slot"]
            physics = {k: x[masks[0]] for k, x in pa.items()}
            actions = {k: x[masks[1]] for k, x in aa.items()}
            lane = dict(lane, physics_dt_s=ref.get("physics_dt_s", .002), reward_names=ref.get("reward_names"),
                        archive_status=ref["status"])
            yield ref, analyze_episode(lane, physics, actions, ref["surface_names"], joints)


def collect(main_run, db, out):
    t = main_run / "training"
    joints = load_json(t / "manifest.json")["joints"]["order_physx"]
    legacy = set((t / "partial-traces/episodes").glob("*/receipt.json"))
    training_archive = set(t.rglob("all-rollouts/*/receipt.json"))
    fixed = set((main_run / "gait-rule").glob("*-robustness/**/all-rollouts/*/receipt.json"))
    fixed.update((main_run / "reliability").rglob("all-rollouts/*/receipt.json"))
    repeat_root = main_run / CONDITION_REPEAT_CASES
    fixed = {path for path in fixed if not path.is_relative_to(repeat_root)}
    known = {row[0] for row in db.execute(
        "select path from sources where analysis_version=? union select path from source_errors where analysis_version=?",
        (ANALYSIS_VERSION, ANALYSIS_VERSION),
    )}
    written = 0
    for receipt in sorted(legacy | training_archive | fixed):
        if str(receipt) in known:
            continue
        try:
            if digest(receipt) != receipt.parent.name:
                raise ValueError(f"Receipt checksum mismatch: {receipt}")
            group = "legacy_selected" if receipt in legacy else _archive_group(receipt, receipt in fixed)
            runs = [read_legacy_episode(receipt, joints)] if receipt in legacy else read_shard(receipt, joints)
            with db:
                for ref, metrics in runs:
                    _save_trial(db, receipt, group, ref, metrics)
                db.execute("insert or replace into sources (path,analysis_version) values(?,?)", (str(receipt), ANALYSIS_VERSION))
                db.execute("delete from source_errors where path=?", (str(receipt),))
            written += 1
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            with db:
                db.execute("insert or replace into source_errors values (?,?,?)", (str(receipt), ANALYSIS_VERSION, str(exc)))
            print(f"Episode analysis source failed {receipt}: {exc}", flush=True)
    written += collect_condition_repeats(repeat_root, db, joints)
    if written:
        summary = [dict(source=group,course=course,height_mm=height,outcome=outcome,episodes=n)
                   for group,course,height,outcome,n in db.execute(
                       "select origin,course,height,outcome,count(*) from episodes where analysis_version=? "
                       "group by origin,course,height,outcome", (ANALYSIS_VERSION,))]
        atomic_json(out / "outcomes.json", summary)
    return written


def _archive_group(path, fixed):
    receipt = load_json(path)
    if (fixed or receipt.get("verification_trials")
            or receipt["policy_mode"] in {"challenger_mean", "recovery_candidate_mean", "mixed_robustness"}):
        return "fixed_test"
    return "full_population"


def _condition_selection(summary_path, summary):
    case = summary_path.parent.resolve()
    plan_path = case / "plan.json"
    if digest(plan_path) != summary["plan_sha256"] or summary["optimizer_updates"] != 0:
        raise ValueError("Condition repeat plan receipt does not match")
    source = load_json(case / "source.json")
    for key in ("checkpoint_sha256", "actor_sha256", "behavior_sha256"):
        if source[key] != summary[key]:
            raise ValueError(f"Condition repeat source does not match {key}")
    if digest(case / "behavior.pt") != summary["checkpoint_sha256"]:
        raise ValueError("Condition repeat behavior checkpoint hash differs")
    plan = load_json(plan_path)
    for key in ("checkpoint_sha256", "actor_sha256", "behavior_sha256"):
        if key in plan and plan[key] != summary[key]:
            raise ValueError(f"Condition repeat trial plan does not match {key}")
    trials = plan["trials"]
    by_id = {trial["id"]: trial for trial in trials}
    episodes = summary["episodes"]
    if (len(trials) != 80 or len(by_id) != len(trials) or len(episodes) != len(trials)
            or len({(trial["block"], trial["slot"]) for trial in trials}) != len(trials)
            or len({trial["seed"] for trial in trials}) != len(trials)
            or {entry["id"] for entry in episodes} != set(by_id)):
        raise ValueError("Condition repeat does not contain the unique preregistered trial set")
    archives = {}
    for entry in episodes:
        trial = by_id[entry["id"]]
        archive = Path(entry["archive"]).resolve(strict=True)
        if not archive.is_relative_to(case):
            raise ValueError("Condition repeat archive is outside its case directory")
        block = archive.relative_to(case).parts[0]
        expected_block = f"block-{trial['block']:02d}"
        if (block.partition("-attempt-")[0] != expected_block
                or archive.parent.parent.name != "all-rollouts" or archive.name != "receipt.json"
                or entry["archive_sha256"] != archive.parent.name
                or trial != entry["trial"] or entry["slot"] != trial["slot"]
                or trial["course"] != summary["course"] or trial["rise_mm"] != summary["rise_mm"]):
            raise ValueError(f"Condition repeat archive assignment differs: {trial['id']}")
        lanes = archives.setdefault(archive, {})
        if trial["slot"] in lanes:
            raise ValueError(f"Repeated physical slot in condition archive: {archive}")
        lanes[trial["slot"]] = entry
    if len(archives) != 4 or any(len(lanes) != 20 for lanes in archives.values()):
        raise ValueError("Expected four sealed blocks covering all 80 condition trials")
    return archives


def _read_condition_block(archive, lanes, summary, joints):
    if digest(archive) != archive.parent.name:
        raise ValueError(f"Condition archive content address differs: {archive}")
    checked = list(read_shard(archive, joints))
    ref = checked[0][0]
    if (ref["status"] != "recorded" or ref["checkpoint_sha256"] != summary["checkpoint_sha256"]
            or ref["behavior_policy_sha256"] != summary["behavior_sha256"]
            or {m["slot"] for _, m in checked} != set(lanes) or len(checked) != len(lanes)):
        raise ValueError(f"Condition archive's behavior or lane set differs: {archive}")
    if {trial["id"]: trial for trial in ref["verification_trials"]} != {
        entry["id"]: entry["trial"] for entry in lanes.values()
    }:
        raise ValueError(f"Condition archive's measured trial identifiers differ: {archive}")
    for _, metrics in checked:
        entry = lanes[metrics["slot"]]
        trace_provenance = metrics["behavior_provenance"] or {}
        if (metrics["outcome"] != entry["outcome"]
                or metrics["accepted_ticks"] != entry["accepted_ticks"]
                or any(trace_provenance.get(key) != value for key, value in entry["trial"].items())):
            raise ValueError(f"Saved condition outcome differs from live trace: {entry['id']}")
        yield ref, metrics, entry["trial"]


def collect_condition_repeats(root, db, joints):
    known = dict(db.execute("select cohort_id,summary_sha256 from condition_repeat_cases"))
    errors = {row[0] for row in db.execute("select path from source_errors where analysis_version=?", (ANALYSIS_VERSION,))}
    written = 0
    for path in sorted(root.glob("*/summary.json")):
        cohort_id = path.parent.name
        if str(path) in errors:
            continue
        try:
            summary = load_json(path)
            if summary.get("status") != "complete":
                continue
            fingerprint = summary["behavior_sha256"]
            course, rise_mm = summary["course"], summary["rise_mm"]
            if (course not in KINDS or rise_mm not in {round(1000 * height) for height in HEIGHTS_M}
                    or len(fingerprint) != 64 or any(char not in "0123456789abcdef" for char in fingerprint)
                    or cohort_id != f"{course}-{rise_mm:03d}-{summary['going_mm']:03d}-{fingerprint}"):
                raise ValueError("Condition case directory differs from its behavior/condition identity")
            summary_sha = digest(path)
            if cohort_id in known:
                if known[cohort_id] != summary_sha:
                    raise ValueError("An already ingested condition summary changed")
                continue
            archives = _condition_selection(path, summary)
            with db:
                for archive, lanes in archives.items():
                    for ref, metrics, trial in _read_condition_block(archive, lanes, summary, joints):
                        _save_trial(db, archive, "fixed_test", ref, metrics, cohort_id=cohort_id, trial_case=trial)
                    db.execute("insert or replace into sources (path,analysis_version) values(?,?)",
                               (str(archive), ANALYSIS_VERSION))
                db.execute("insert into condition_repeat_cases values(?,?,?,?)",
                           (cohort_id, str(path), summary_sha, len(summary["episodes"])))
            written += len(archives)
        except (OSError, ValueError, KeyError, IndexError, TypeError, sqlite3.IntegrityError) as exc:
            with db:
                db.execute("insert or replace into source_errors values (?,?,?)", (str(path), ANALYSIS_VERSION, str(exc)))
            print(f"Condition repeat cohort failed {path}: {exc}", flush=True)
    return written


def _save_trial(db, receipt, group, ref, metrics, *, cohort_id=None, trial_case=None):
    provenance = metrics.get("behavior_provenance") or {}
    mode = provenance.get("policy_mode") or ref["policy_mode"]
    seed = provenance.get("seed", ref.get("seed"))
    if trial_case is not None:
        mode = trial_case["policy_mode"]
        seed = trial_case["seed"]
    trial_id = trial_case["id"] if trial_case is not None else provenance.get("id")
    trial = dict(metrics, run_id=ref["run_id"], policy_mode=mode, trial_seed=seed,
                 archive_policy_mode=ref["policy_mode"], analysis_version=ANALYSIS_VERSION,
                 checkpoint_sha256=ref.get("checkpoint_sha256"), behavior_policy_sha256=ref["behavior_policy_sha256"],
                 archive_group=group, source=str(receipt), cohort_id=cohort_id, trial_id=trial_id,
                 fixed_trial=trial_case)
    db.execute("""insert or replace into episodes
        (source,slot,origin,course,height,outcome,metrics,policy_mode,trial_seed,analysis_version,cohort_id,trial_id)
        values (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (str(receipt), metrics["slot"], group, metrics["course"], round(1000*metrics["rise_m"]),
         metrics["outcome"], json.dumps(trial, allow_nan=False), mode, None if seed is None else str(seed), ANALYSIS_VERSION,
         cohort_id, trial_id))


def setup_schema(db):
    db.execute("create table if not exists sources (path text primary key)")
    db.execute("create table if not exists episodes (source text,slot integer,origin text,course text,height integer,"
               "outcome text,metrics text,primary key(source,slot))")
    db.execute("create table if not exists source_errors (path text primary key, analysis_version integer, error text)")
    db.execute("create table if not exists condition_repeat_cases (cohort_id text primary key, "
               "summary_path text, summary_sha256 text, trial_count integer)")
    for table, definitions in (
        ("sources", ("analysis_version integer not null default 0",)),
        ("episodes", ("analysis_version integer not null default 0", "policy_mode text", "trial_seed text",
                      "cohort_id text", "trial_id text")),
    ):
        names = {column[1] for column in db.execute(f"pragma table_info({table})")}
        for definition in definitions:
            if definition.split()[0] not in names:
                db.execute(f"alter table {table} add column {definition}")
    db.execute("create unique index if not exists unique_condition_repeat_trial "
               "on episodes(cohort_id,trial_id) where cohort_id is not null")
    db.execute(f"pragma user_version={SCHEMA_VERSION}")
    db.commit()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("--watch",action="store_true")
    args=p.parse_args();out=args.run / "reliability";out.mkdir(exist_ok=True)
    with sqlite3.connect(out / "episode-analysis.sqlite",timeout=30) as db:
        db.execute("pragma journal_mode=wal")
        setup_schema(db)
        while True:
            try:
                collect(args.run,db,out)
                counts = [db.execute(f"select count(*) from {table} where analysis_version=?", (ANALYSIS_VERSION,)).fetchone()[0]
                          for table in ("sources", "episodes", "source_errors")]
                atomic_json(out/"analysis-status.json",dict(
                    status="degraded" if counts[2] else "ok", analysis_version=ANALYSIS_VERSION,
                    schema_version=SCHEMA_VERSION,
                    updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                    sources=counts[0], trials=counts[1], source_errors=counts[2],
                ))
            except Exception as exc:
                atomic_json(out/"analysis-status.json",dict(status="error",error=str(exc)));print(str(exc),flush=True)
                if not args.watch:raise
            if not args.watch:break
            time.sleep(15)


if __name__ == "__main__":
    main()
