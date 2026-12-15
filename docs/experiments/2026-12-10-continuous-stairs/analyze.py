# Author: Codex (IIC)
"""Independently join contact evidence, optical geometry, model inputs and safety stops."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent / "2026-12-10-stair-descent/data-integrity"))
import audit as integrity

existing = integrity.existing
equal = np.testing.assert_array_equal
SIDES = ("left", "right")


def first_side(times):
    pairs = [(v, SIDES[i]) for i, v in enumerate(times) if v is not None]
    if len(pairs) == 2 and pairs[0][0] == pairs[1][0]:
        return "both"
    return min(pairs)[1] if pairs else "unobserved"


def contact_events(phy, times, result, folder):
    count = len(times)
    steps, feet = phy["contact_step"], phy["contact_foot"]
    geom = phy["contact_terrain_geom"]
    force = phy["contact_wrench_local"][:, 0]
    accepted_top = ((feet >= 0) & phy["contact_top"] & (phy["contact_dist_m"] <= 0)
                    & (steps < count) & (force > 0))
    events, records, loads_by_surface = {}, [], {}
    levels = result["course"]["step_count"]
    course = result["continuous_course"]
    threshold = course["support_threshold_n"]
    required = course["support_min_steps"]
    assert required == 20
    names = list(phy["geom_names"])
    for role, prefix in (("ascent", "iic_tread_"), ("down", "iic_down_tread_"), ("upper", "iic_upper_platform"),
                         ("lower", "iic_landing")):
        for level in range(1, (levels if role in ("ascent", "down") else 1) + 1):
            name = prefix + str(level) if role in ("ascent", "down") else prefix
            timing = []
            for side, foot in enumerate(SIDES):
                select = accepted_top & (geom == names.index(name)) & (feet == side)
                loads = np.bincount(steps[select], weights=force[select], minlength=count)
                loads_by_surface[(name, side)] = loads
                loaded = np.flatnonzero(loads > 0)
                supported = loads >= threshold
                if role == "down":
                    t = course["upper_support_s"]
                    supported &= (times >= t) if t is not None else False
                window = np.convolve(supported.astype(np.int64), np.ones(required, np.int64), "valid")
                valid = np.flatnonzero(window == required) + required - 1
                first = float(times[valid[0]]) if len(valid) else None
                timing.append(first)
                start = int(loaded[0]) if len(loaded) else None
                records.append(dict(run_id=folder.name, stage=role, surface=name, level=level, foot=foot,
                              positive_load_first_pre_s=None if start is None else phy["time_pre_s"][start],
                              sustained_first_post_s=first, peak_normal_force_n=float(loads.max()),
                              loaded_candidate_intervals=int(len(loaded))))
            events[(role, level)] = timing
    # Independently find the first qualifying opposite-foot window at each elevation.
    # Level N is flush with the adjoining destination. Ground contacts skip the evaluator.
    floor_steps = np.unique(steps[accepted_top & (geom == names.index("iic_floor"))])
    base = np.ones(count, dtype=bool)
    base[floor_steps] = False
    for phase, prefix, flush, label in (("ascent", "iic_tread_", "iic_upper_platform", "ascent"),
                                        ("down", "iic_down_tread_", "iic_landing", "descent")):
        mask = base.copy()
        if phase == "ascent" and course["upper_crossed_s"] is not None:
            mask &= phy["time_pre_s"][:count] <= course["upper_crossed_s"] + 1e-10
        if phase == "down":
            t = course["upper_support_s"]
            mask &= times > t + 1e-10 if t is not None else False
        selected = np.flatnonzero(mask)
        previous = [-1, -1]
        for level in range(1, levels + 1):
            indices = []
            for side, reported in enumerate(course[label + "_support_s_by_level_side"][level-1]):
                loads = loads_by_surface[(prefix + str(level), side)]
                if level == levels:
                    loads = loads + loads_by_surface[(flush, side)]
                eligible = (selected > previous[1-side]) & (loads[selected] >= threshold)
                starts = np.flatnonzero(np.convolve(eligible.astype(int), np.ones(required,int), "valid") == required) if len(selected) >= required else []
                first_ix = int(selected[starts[0] + required - 1]) if len(starts) else count
                indices.append(first_ix)
                if first_ix == count:
                    assert reported is None, (folder, label, level, side, reported)
                else:
                    existing.close(times[first_ix], reported)
            previous = indices
    return events, records, loads_by_surface


def audit_one(arg):
    folder, rec, source = arg
    meta, result, terrain = [existing.read(folder / name) for name in ("manifest.json", "result.json", "terrain.json")]
    trial = dict(**rec, source_commit=source, initial_y_m=rec["y_m"], initial_knee_offset_rad=0,
                 depth_delay_ticks=0, landing_hold_s=1, rise_m=rec["height_m"], step_count=4,
                 approach_m=.85, width_m=1.30, raw_path=folder.name, stage="continuous")
    files = {str(f.relative_to(folder.parent)):existing.digest(f) for f in folder.rglob("*") if f.is_file()}
    counts = defaultdict(dict)
    audited = existing.audit_episode(folder, trial, files, counts)
    assert sum(map(len, counts.values())) == 80 and meta["camera"]["ray_query"] == "mj_ray"
    assert meta["duration_limit_s"] == 24 and meta["forward_m_s"] == .5
    assert terrain["measured_material"] is None
    equal(rec["command"][1:], meta["argv"])
    course = result["continuous_course"]
    arrays = existing.arrays
    phy, depth, pol, cmd = (arrays(folder/(key + ".npz")) for key in
                           ("physics_steps", "depth_frames", "policy_steps", "commands"))
    states = integrity.verify_state(folder, phy, meta["physics_dt_s"])
    nrays, ray_error = integrity.verify_geometry(depth, terrain, meta["camera"])
    end = meta["accepted_steps"]
    times = phy["time_post_s"][:end]
    existing.close(times, .002 * np.arange(1, end + 1))
    assert np.all(phy["accepted"][:end]) and len(phy["accepted"]) - end <= 1
    target_command = np.zeros_like(cmd["velocity_command"])
    first_landing = result["landing_first_reached_s"]
    idx = np.arange(meta["inferences"])
    forward = idx >= 50
    if first_landing is not None:
        forward &= pol["time_s"] < first_landing - 1e-9
    target_command[forward, 0] = .5
    equal(cmd["velocity_command"], target_command)
    events, surfaces, loads = contact_events(phy, times, result, folder)
    upper_times = [v for v in events[("upper", 1)] if v is not None]
    if upper_times:
        existing.close(course["upper_support_s"], min(upper_times))
    else:
        assert course["upper_support_s"] is None
    up, down = course["ascent_ordered_levels"], course["descent_ordered_levels"]
    upper, cross = course["upper_support_s"], course["upper_crossed_s"]
    first_down = any(t is not None for t in events[("down", 1)])
    phase = ("lower_hold" if first_landing is not None else "descent" if first_down else
             "upper_crossed" if cross is not None else "upper_support" if upper is not None else "ascent")
    cutoff = result["sim_time_s"]
    assert abs(cutoff - times[-1]) < 1e-9
    row = dict(run_id=folder.name, seed=rec["seed"], y_m=rec["y_m"], height_m=rec["height_m"], going_m=rec["going_m"],
               status=rec["status"], outcome=result["outcome"], last_event_phase=phase, last_accepted_s=cutoff,
               ascent_ordered=up, ascent_first_tread_foot=first_side(events[("ascent", 1)]),
               upper_support_s=upper, upper_crossed_s=cross, descent_ordered=down, first_descent_support=int(first_down),
               descent_first_tread_foot=first_side(events[("down", 1)]), lower_reached_s=first_landing,
               final_continuous_stop_s=result["continuous_stopped_s"], max_forward_m=result["max_progress_x_m"],
               frames=meta["frames"], inferences=meta["inferences"], candidates=meta["candidate_steps"], accepted=end,
               state_samples=states, terrain_depths_verified=nrays, max_terrain_error_mm=ray_error,
               crop_valid_median=float(np.median(np.isfinite(depth["raw_axial_m"][:,18:,16:-16]).mean(axis=(1,2)))),
               position_command_clips=audited["position_command_clips"], rate_command_clips=audited["rate_command_clips"],
               torque_command_clips=audited["torque_command_clips"], raw_path=str(folder.relative_to(folder.parent.parent)))
    if result["outcome"] == "landing_stabilized":
        assert up == down == 4 and cross is not None and row["final_continuous_stop_s"] >= 1.-1e-12
    if first_landing is not None:
        # Recompute every held interval from accepted solver loads and pre-step body kinematics.
        idx = np.arange(1, end)
        torso = phy["body_xyz_m"][idx-1,0]
        rot = existing.rotation(phy["body_quat_wxyz"][idx-1,0])
        twist = phy["body_twist_world"][idx-1,0]
        truth = result["course"]
        held = ((phy["time_pre_s"][idx] >= first_landing - 1e-10) &
                (loads["iic_landing",0][idx] > 0) & (loads["iic_landing",1][idx] > 0) &
                (truth["finish_x_m"] <= torso[:,0]) & (torso[:,0] <= truth["landing_end_x_m"]) &
                (np.abs(torso[:,1]) < .5*truth["width_m"]) & (torso[:,2] > truth["landing_z_m"]+.5) &
                (rot[:,2,2] > .8) & (np.linalg.norm(twist[:,3:5],axis=1) <= .10))
        trailing = np.count_nonzero(np.cumprod(held[::-1]))
        # A guard can interrupt a policy period before its summary updates. Only finalized full ticks
        # carry an exact hold length in the top-level status.
        if result["outcome"] != "hardware_limit_exceeded":
            existing.close(trailing*.002,result["continuous_stopped_s"])
    failures = []
    if (folder/"rejected_step.json").is_file():
        rejected = existing.read(folder/"rejected_step.json")
        assert end == rejected["physics_step"]
        for v in rejected["violations"]:
            tick, j = rejected["inference_id"], v["index"]
            image = pol["frame_id"][tick,-1]
            failures.append(dict(run_id=folder.name, phase=phase, last_accepted_s=cutoff,
                  rejected_s=rejected["candidate_sim_s"], physics_step=end, inference_id=tick, policy_s=pol["time_s"][tick],
                  depth_history_ids=" ".join(map(str,pol["frame_id"][tick])), last_exposure_s=depth["exposure_s"][image],
                  last_crop_valid_fraction=np.isfinite(depth["raw_axial_m"][image,18:,16:-16]).mean(),
                  left_sole_clearance_before_m=phy["foot_clearance_m"][end-1,0],
                  right_sole_clearance_before_m=phy["foot_clearance_m"][end-1,1],
                  joint=v["joint"], field=v["field"], lower=v["lower"], upper=v["upper"], rejected_value=v["value"],
                  excess=v["excess"], action=pol["action"][tick,j], mapped_q_rad=cmd["mapped_target_rad"][tick,j],
                  applied_target_rad=cmd["applied_target_rad"][tick,j], last_safe_q_rad=phy["q_pre_rad"][end,j],
                  last_safe_dq_rad_s=phy["dq_pre_rad_s"][end,j], requested_nm=phy["torque_requested_nm"][end,j],
                  applied_nm=phy["torque_applied_nm"][end,j]))
    # Point to the earliest physical evidence of the terminal classification.
    # For a skipped ordered level, absence becomes final once the torso passes the deck edge.
    outcome = result["outcome"]
    if outcome == "hardware_limit_exceeded":
        ix, why = end, failures[0]["field"] + "/" + failures[0]["joint"]
    elif outcome == "course_exit":
        floor = list(phy["geom_names"]).index("iic_floor")
        first = ((phy["contact_terrain_geom"] == floor) & (phy["contact_foot"]>=0) &
                 phy["contact_top"] & (phy["contact_dist_m"]<=0) &
                 (phy["contact_wrench_local"][:,0]>0) & (phy["contact_step"]<end))
        k = int(np.flatnonzero(first)[0])
        ix, why = int(phy["contact_step"][k]), "positive floor load/" + SIDES[int(phy["contact_foot"][k])]
    elif outcome == "incomplete_ascent":
        ix = int(np.argmin(abs(phy["time_pre_s"][:end] - cross)))
        why = "ordered ascent level " + str(up+1) + " missing at upper exit"
    else:
        ix, why = end-1, outcome
    tick = int(phy["inference_id"][ix])
    image = int(pol["frame_id"][tick,-1])
    context = dict(run_id=folder.name, outcome=outcome, evidence=why, step=ix,
                   accepted=bool(phy["accepted"][ix]), evidence_pre_s=phy["time_pre_s"][ix],
                   evidence_post_s=phy["time_post_s"][ix], terminal_accepted_s=cutoff,
                   inference_id=tick, policy_s=pol["time_s"][tick], newest_frame_id=image,
                   newest_exposure_s=depth["exposure_s"][image],
                   valid_crop_fraction=np.isfinite(depth["raw_axial_m"][image,18:,16:-16]).mean(),
                   policy_action_l2=np.linalg.norm(pol["action"][tick]), actual_pose_x_m=phy["body_xyz_m"][ix,0,0],
                   actual_pose_y_m=phy["body_xyz_m"][ix,0,1], left_ankle_x_m=phy["body_xyz_m"][ix,1,0],
                   left_ankle_y_m=phy["body_xyz_m"][ix,1,1], right_ankle_x_m=phy["body_xyz_m"][ix,2,0],
                   right_ankle_y_m=phy["body_xyz_m"][ix,2,1], floor_contact_x_m=None, floor_contact_y_m=None,
                   floor_force_n=None, max_abs_applied_torque_nm=np.max(abs(phy["torque_applied_nm"][ix])),
                   max_abs_joint_speed_rad_s=np.max(abs(phy["dq_post_rad_s"][ix])))
    if outcome == "course_exit":
        context.update(floor_contact_x_m=phy["contact_pos_m"][k,0],floor_contact_y_m=phy["contact_pos_m"][k,1],
                       floor_force_n=phy["contact_wrench_local"][k,0])
    return row, surfaces, failures, context


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    plan, stage = [existing.read(args.raw/f) for f in ("plan.json", "stage-results.json")]
    assert len(stage["records"]) == len(plan["trials"]) == 50
    for p, r in zip(plan["trials"],stage["records"]):
        for k,v in p.items():
            equal(v,r[k])
    assert all(r["status"] == "VALID" for r in stage["records"]), "Inspect invalid trials before aggregation"
    with ProcessPoolExecutor(args.workers) as pool:
        data = list(pool.map(audit_one, [(args.raw/"episodes"/r["run_id"],r,stage["source"]) for r in stage["records"]]))
    trials = [r for r, _, _, _ in data]
    write_csv(args.output/"trials.csv", trials)
    write_csv(args.output/"support.csv", [e for _, support, _, _ in data for e in support])
    write_csv(args.output/"terminal-evidence.csv", [context for _, _, _, context in data])
    guards = [e for _, _, items, _ in data for e in items]
    if guards:
        write_csv(args.output/"guards.csv", guards)
    condition_rows = []
    for condition in plan["conditions"]:
        subset = [r for r in trials if all(r[k] == v for k,v in condition.items())]
        counts = Counter(r["outcome"] for r in subset)
        crossed = [r for r in subset if r["upper_crossed_s"] is not None]
        done = counts["landing_stabilized"]
        condition_rows.append(dict(**condition, trials=len(subset), valid=len(subset), invalid=0,
            ascent_all=sum(r["ascent_ordered"] == 4 for r in subset), upper_supported=sum(r["upper_support_s"] is not None for r in subset),
            upper_crossed=len(crossed), ascent_all_upper_crossed=sum(r["ascent_ordered"] == 4 for r in crossed),
            first_down_supported=sum(r["first_descent_support"] for r in subset),
            down_all=sum(r["descent_ordered"] == 4 for r in subset), lower_arrived=sum(r["lower_reached_s"] is not None for r in subset),
            whole_success=done, whole_fail=len(subset)-done, whole_success_given_crossing=done,
            denominator_given_crossing=len(crossed), **{k:counts[k] for k in sorted(set(r["outcome"] for r in trials))},
            first_up_left=sum(r["ascent_first_tread_foot"]=="left" for r in subset),first_up_right=sum(r["ascent_first_tread_foot"]=="right" for r in subset),
            first_down_left=sum(r["descent_first_tread_foot"]=="left" for r in subset),first_down_right=sum(r["descent_first_tread_foot"]=="right" for r in subset)))
    write_csv(args.output/"conditions.csv", condition_rows)


if __name__ == "__main__":
    main()
