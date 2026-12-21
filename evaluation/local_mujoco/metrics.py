#!/usr/bin/env python3
"""Compute the 7 common physical evaluation metrics from a recorded MuJoCo episode."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from simulation.policy.check_continuous import first_streak, level_times

EDGE_MARGIN_M = 0.015
HOLD_REQUIRED_TICKS_500HZ = 500
SUPPORT_DURATION_S = 0.040
VALID_TERMINATION_REASONS = (
    "complete",
    "fall",
    "course_exit",
    "hardware_limit",
    "deadline",
    "runtime_error",
)


def _quat_rotate_points(quat_wxyz, local_pts):
    """Rotate local_pts (..., K, 3) by unit quaternions quat_wxyz (..., 4) in [w, x, y, z] order."""
    w = quat_wxyz[..., 0:1]
    xyz = quat_wxyz[..., 1:4]
    # Broadcast quat across K points: shape (..., 1, 3) and (..., 1, 1)
    w = w[..., None, :]
    q = xyz[..., None, :]
    t = 2.0 * np.cross(q, local_pts)
    return local_pts + w * t + np.cross(q, t)


def _tread_bounds(terrain_json, course):
    """Return dict mapping geom_id -> (name, x_front, effective_x_back, raw_x_back, y_min, y_max)."""
    terrain = course["terrain"]
    n_steps = int(course["step_count"])
    bounds = {}
    for geom in terrain_json["world_geoms"]:
        name = geom["name"]
        if not (name.startswith("iic_tread_") or name.startswith("iic_down_tread_")):
            continue
        pos = geom["pos"]
        size = geom["size"]
        x_front = float(pos[0] - size[0])
        raw_x_back = float(pos[0] + size[0])
        y_min = float(pos[1] - size[1])
        y_max = float(pos[1] + size[1])
        eff_x_back = raw_x_back
        # Flush final tread shares the exact same elevation with the adjoining platform/landing,
        # so there is no physical drop-off or riser edge at the internal seam.
        if terrain == "stairs" and name == f"iic_tread_{n_steps}":
            eff_x_back = float(course["landing_end_x_m"])
        elif terrain == "stairs_down" and name == f"iic_tread_{n_steps}":
            eff_x_back = float(course["landing_end_x_m"])
        elif terrain == "stairs_up_down" and name == f"iic_tread_{n_steps}":
            eff_x_back = float(course["descent_start_x_m"])
        elif terrain == "stairs_up_down" and name == f"iic_down_tread_{n_steps}":
            eff_x_back = float(course["landing_end_x_m"])
        bounds[int(geom["id"])] = {
            "name": name,
            "x_front": x_front,
            "x_back": eff_x_back,
            "raw_x_back": raw_x_back,
            "y_min": y_min,
            "y_max": y_max,
        }
    return bounds


def _runtime_error_metrics(model_name, episode_spec, error_message, raw_outcome="runtime_error"):
    return {
        "model": model_name,
        "panel": episode_spec["panel"],
        "episode_id": episode_spec["episode_id"],
        "seed": int(episode_spec["seed"]),
        "course": episode_spec["course"],
        "step_height_cm": episode_spec["step_height_cm"],
        "step_depth_cm": episode_spec["step_depth_cm"],
        "expected_steps": int(episode_spec["expected_steps"]),
        "perturbation": episode_spec["perturbation"],
        # 7 core metrics
        "completion": 0,
        "pass_rate": None,
        "edge_violation_rate": None,
        "mean_feet_slide": None,
        "mean_action_rate": None,
        "peak_torque_ratio": None,
        "termination_reason": "runtime_error",
        # diagnostics
        "passed_steps": None,
        "strict_hold_ticks": 0,
        "sim_time_s": None,
        "effective_friction_min": None,
        "effective_friction_max": None,
        "depth_delay_exposures": int(episode_spec["depth_delay_exposures"]),
        "raw_outcome": raw_outcome,
        "error_message": error_message,
        "diagnostics": {},
    }


def evaluate_episode(episode_dir, episode_spec, model_name):
    folder = Path(episode_dir)
    result_path = folder / "result.json"
    manifest_path = folder / "manifest.json"
    terrain_path = folder / "terrain.json"

    if not result_path.is_file():
        return _runtime_error_metrics(model_name, episode_spec, "Missing result.json")

    result = json.loads(result_path.read_text(encoding="utf-8"))
    raw_outcome = result.get("outcome", "runtime_error")
    if raw_outcome == "runtime_error" or not manifest_path.is_file() or not terrain_path.is_file():
        return _runtime_error_metrics(
            model_name,
            episode_spec,
            result.get("error_message") or result.get("reason") or "Episode failed before trace completion",
            raw_outcome=raw_outcome,
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    terrain_json = json.loads(terrain_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE" or result.get("trace_status") != "COMPLETE":
        return _runtime_error_metrics(
            model_name,
            episode_spec,
            f"Incomplete trace: manifest={manifest.get('status')}, result={result.get('trace_status')}",
            raw_outcome=raw_outcome,
        )

    course = result["course"]
    terrain_kind = result["terrain"]
    n_flight = int(course["step_count"])
    expected_steps = 2 * n_flight if terrain_kind == "stairs_up_down" else n_flight
    dt = float(manifest["physics_dt_s"])
    support_ticks = round(SUPPORT_DURATION_S / dt)
    mass_kg = float(manifest["simulation_total_mass_kg"])
    g_mag = float(np.linalg.norm(manifest["gravity_m_s2"]))
    threshold_n = 0.10 * mass_kg * g_mag
    urdf_limits = np.asarray(manifest["urdf_effort_limits_nm"], dtype=float)
    edu_limits = np.asarray(manifest["edu_effort_limits_nm"], dtype=float)

    with (
        np.load(folder / "physics_steps.npz", allow_pickle=False) as p,
        np.load(folder / "policy_steps.npz", allow_pickle=False) as pol,
        np.load(folder / "commands.npz", allow_pickle=False) as cmd,
        np.load(folder / "replay.npz", allow_pickle=False) as rep,
    ):
        accepted = p["accepted"]
        n_acc = int(accepted.sum())
        hw_within_limits = bool(result["hardware_limits"]["state_within_limits"]) and (n_acc == len(accepted))

        geom_names = [str(x) for x in p["geom_names"].tolist()]
        c_step = p["contact_step"]
        c_foot = p["contact_foot"]
        c_terr = p["contact_terrain_geom"]
        c_dist = p["contact_dist_m"]
        c_top = p["contact_top"]
        c_force = p["contact_wrench_local"][:, 0]
        c_slip = p["contact_slip_speed_m_s"]
        c_pos = p["contact_pos_m"]
        c_fric = p["contact_friction_slide"] if "contact_friction_slide" in p else None

        valid_any_terrain = (c_step < n_acc) & (c_foot >= 0) & (c_terr >= 0) & (c_dist <= 0.0) & (c_force > 0.0)
        valid_top = valid_any_terrain & c_top

        if c_fric is not None and np.any(valid_any_terrain):
            eff_fric_min = float(np.min(c_fric[valid_any_terrain]))
            eff_fric_max = float(np.max(c_fric[valid_any_terrain]))
        else:
            eff_fric_min = None
            eff_fric_max = None

        def surface_forces(name):
            loads = np.zeros((n_acc, 2), dtype=float)
            if name not in geom_names:
                return loads
            idx = geom_names.index(name)
            mask = valid_top & (c_terr == idx)
            if np.any(mask):
                np.add.at(loads, (c_step[mask], c_foot[mask]), c_force[mask])
            return loads

        # Reconstruct pre-step body kinematics for every accepted interval i in [0, n_acc).
        if n_acc > 0:
            init_xyz = rep["initial_body_xyz_m"] if "initial_body_xyz_m" in rep else p["body_xyz_m"][0]
            init_quat = rep["initial_body_quat_wxyz"] if "initial_body_quat_wxyz" in rep else p["body_quat_wxyz"][0]
            pre_body_xyz = np.concatenate([init_xyz[None, :, :], p["body_xyz_m"][: n_acc - 1]], axis=0)
            pre_body_quat = np.concatenate([init_quat[None, :, :], p["body_quat_wxyz"][: n_acc - 1]], axis=0)
            pre_torso_vel = np.concatenate(
                [np.zeros((1, 3), dtype=float), p["body_twist_world"][: n_acc - 1, 0, 3:]], axis=0
            )
        else:
            pre_body_xyz = np.empty((0, 3, 3), dtype=float)
            pre_body_quat = np.empty((0, 3, 4), dtype=float)
            pre_torso_vel = np.empty((0, 3), dtype=float)

        pre_torso_xyz = pre_body_xyz[:, 0, :]
        pre_torso_quat = pre_body_quat[:, 0, :]
        upright_pre = 1.0 - 2.0 * (pre_torso_quat[:, 1] ** 2 + pre_torso_quat[:, 2] ** 2)

        # Eligibility mask (excluding terminal outside-floor contact steps).
        eligible = np.ones(n_acc, dtype=bool)
        if terrain_kind in ("stairs_down", "stairs_up_down"):
            floor_steps = np.flatnonzero(surface_forces("iic_floor").any(axis=1))
            if len(floor_steps):
                eligible[int(floor_steps[0]) :] = False
        elif terrain_kind == "stairs" and "iic_floor" in geom_names:
            floor_id = geom_names.index("iic_floor")
            floor_mask = valid_top & (c_terr == floor_id)
            if np.any(floor_mask):
                cx = c_pos[floor_mask, 0]
                cy = c_pos[floor_mask, 1]
                off_course = (
                    (np.abs(cy) > course["width_m"] / 2.0)
                    | (cx < -1.0)
                    | (cx > course["start_x_m"] + 0.01)
                )
                if np.any(off_course):
                    first_off = int(np.min(c_step[floor_mask][off_course]))
                    eligible[first_off:] = False

        t1 = p["time_post_s"][:n_acc]

        # Metric 2: pass_rate (ordered steps passed / expected steps).
        upper_crossed = True
        ascent_levels = None
        descent_levels = None
        if terrain_kind == "stairs":
            levels = [surface_forces(f"iic_tread_{k + 1}") for k in range(n_flight)]
            levels[-1] += surface_forces("iic_landing")
            est = level_times(levels, eligible, support_ticks, threshold_n, t1)
            ascent_levels = sum(any(t is not None for t in row) for row in est)
            passed_steps = ascent_levels
        elif terrain_kind == "stairs_down":
            levels = [surface_forces(f"iic_tread_{k + 1}") for k in range(n_flight)]
            levels[-1] += surface_forces("iic_landing")
            est = level_times(levels, eligible, support_ticks, threshold_n, t1)
            descent_levels = sum(any(t is not None for t in row) for row in est)
            passed_steps = descent_levels
        elif terrain_kind == "stairs_up_down":
            upper = surface_forces("iic_upper_platform")
            lower = surface_forces("iic_landing")
            ends = [first_streak((side >= threshold_n) & eligible, support_ticks) for side in upper.T]
            upper_completed = min((i for i in ends if i is not None), default=None)
            descending = eligible & (np.arange(n_acc) > (n_acc if upper_completed is None else upper_completed))
            within_width = np.abs(pre_torso_xyz[:, 1]) <= course["width_m"] / 2.0
            crossed = np.flatnonzero(descending & within_width & (pre_torso_xyz[:, 0] >= course["descent_start_x_m"]))
            upper_crossed = len(crossed) > 0
            ascending = eligible.copy()
            if upper_crossed:
                ascending[int(crossed[0]) + 1 :] = False
            up_loads = [surface_forces(f"iic_tread_{k + 1}") for k in range(n_flight)]
            up_loads[-1] += upper
            up_est = level_times(up_loads, ascending, support_ticks, threshold_n, t1)
            ascent_levels = sum(any(t is not None for t in row) for row in up_est)
            down_loads = [surface_forces(f"iic_down_tread_{k + 1}") for k in range(n_flight)]
            down_loads[-1] += lower
            down_est = level_times(down_loads, descending, support_ticks, threshold_n, t1)
            descent_levels = sum(any(t is not None for t in row) for row in down_est)
            passed_steps = ascent_levels + descent_levels
        else:
            passed_steps = 0

        pass_rate = float(passed_steps) / float(expected_steps) if expected_steps > 0 else None

        # Metric 1: completion (strict 500 Hz 500-tick landing hold + ordered steps + 0 hardware violations).
        landing_loads = surface_forces("iic_landing")
        if n_acc > 0:
            inf_ids = p["inference_id"][:n_acc]
            cmd_v = cmd["velocity_command"][inf_ids]
            cmd_zero = (cmd_v == 0.0).all(axis=1)
            in_zone = (
                (pre_torso_xyz[:, 0] >= course["finish_x_m"])
                & (pre_torso_xyz[:, 0] <= course["landing_end_x_m"])
                & (np.abs(pre_torso_xyz[:, 1]) < course["width_m"] / 2.0)
                & (pre_torso_xyz[:, 2] > course["landing_z_m"] + 0.5)
                & (upright_pre > 0.8)
            )
            strict_mask = (
                eligible
                & in_zone
                & cmd_zero
                & (np.linalg.norm(pre_torso_vel, axis=1) <= 0.10)
                & (landing_loads >= threshold_n).all(axis=1)
            )
            strict_mask[0] = False
            edges = np.flatnonzero(np.diff(np.r_[False, strict_mask, False]))
            strict_hold_ticks = int(np.diff(edges.reshape(-1, 2), axis=1).max()) if len(edges) else 0
        else:
            strict_hold_ticks = 0

        all_steps_passed = (passed_steps == expected_steps) and upper_crossed
        no_terminal_fail = raw_outcome not in ("fall", "course_exit", "hardware_limit_exceeded", "runtime_error", "invalid")
        completion = int(all_steps_passed and strict_hold_ticks >= HOLD_REQUIRED_TICKS_500HZ and hw_within_limits and no_terminal_fail)

        # Metric 3: edge_violation_rate (valid tread support foot samples violating 15 mm edge margin).
        tread_bounds = _tread_bounds(terrain_json, course)
        tread_gids = sorted(tread_bounds.keys())
        n_tread_support_samples = 0
        n_edge_violations = 0
        n_contact_point_violations = 0
        if n_acc > 0 and tread_gids:
            gid_to_col = {gid: idx for idx, gid in enumerate(tread_gids)}
            tread_loads = np.zeros((n_acc, 2, len(tread_gids)), dtype=float)
            for gid, col in gid_to_col.items():
                mask = valid_top & (c_terr == gid)
                if np.any(mask):
                    np.add.at(tread_loads[:, :, col], (c_step[mask], c_foot[mask]), c_force[mask])
            total_tread_load = tread_loads.sum(axis=2)
            support_mask = (total_tread_load >= threshold_n) & eligible[:, None]
            sample_steps, sample_feet = np.nonzero(support_mask)
            n_tread_support_samples = int(len(sample_steps))

            if n_tread_support_samples > 0:
                primary_col = np.argmax(tread_loads[sample_steps, sample_feet], axis=1)
                x_front = np.array([tread_bounds[tread_gids[c]]["x_front"] for c in primary_col])
                x_back = np.array([tread_bounds[tread_gids[c]]["x_back"] for c in primary_col])
                y_min = np.array([tread_bounds[tread_gids[c]]["y_min"] for c in primary_col])
                y_max = np.array([tread_bounds[tread_gids[c]]["y_max"] for c in primary_col])

                sole_local = p["sole_local_pos_m"]  # (2, 4, 3)
                sole_rad = p["sole_radius_m"]  # (2, 4)
                foot_xyz = pre_body_xyz[sample_steps, sample_feet + 1]  # (M, 3)
                foot_quat = pre_body_quat[sample_steps, sample_feet + 1]  # (M, 4)
                pts_local = sole_local[sample_feet]  # (M, 4, 3)
                rads = sole_rad[sample_feet]  # (M, 4)
                pts_world = foot_xyz[:, None, :] + _quat_rotate_points(foot_quat, pts_local)
                sole_x_min = np.min(pts_world[:, :, 0] - rads, axis=1)
                sole_x_max = np.max(pts_world[:, :, 0] + rads, axis=1)
                sole_y_min = np.min(pts_world[:, :, 1] - rads, axis=1)
                sole_y_max = np.max(pts_world[:, :, 1] + rads, axis=1)
                violated = (
                    (sole_x_min < x_front + EDGE_MARGIN_M)
                    | (sole_x_max > x_back - EDGE_MARGIN_M)
                    | (sole_y_min < y_min + EDGE_MARGIN_M)
                    | (sole_y_max > y_max - EDGE_MARGIN_M)
                )
                n_edge_violations = int(np.count_nonzero(violated))

                # Secondary diagnostic: contact-point-only 15 mm check
                tread_set = set(tread_gids)
                tread_contact_mask = valid_top & np.isin(c_terr, tread_gids)
                if np.any(tread_contact_mask):
                    tc_steps = c_step[tread_contact_mask]
                    tc_feet = c_foot[tread_contact_mask]
                    tc_terr = c_terr[tread_contact_mask]
                    tc_pos = c_pos[tread_contact_mask]
                    pt_viol_grid = np.zeros((n_acc, 2), dtype=bool)
                    for step_i, foot_i, gid_i, pos_i in zip(tc_steps, tc_feet, tc_terr, tc_pos):
                        if gid_i in tread_set:
                            b = tread_bounds[int(gid_i)]
                            if (
                                pos_i[0] < b["x_front"] + EDGE_MARGIN_M
                                or pos_i[0] > b["x_back"] - EDGE_MARGIN_M
                                or pos_i[1] < b["y_min"] + EDGE_MARGIN_M
                                or pos_i[1] > b["y_max"] - EDGE_MARGIN_M
                            ):
                                pt_viol_grid[int(step_i), int(foot_i)] = True
                    n_contact_point_violations = int(np.count_nonzero(pt_viol_grid[sample_steps, sample_feet]))

        edge_violation_rate = (
            float(n_edge_violations) / float(n_tread_support_samples) if n_tread_support_samples > 0 else None
        )

        # Metric 4: mean_feet_slide (load-weighted tangential slip speed over valid top contacts; NA if 0).
        valid_slide = valid_top & np.isfinite(c_slip)
        n_valid_slide_contacts = int(np.count_nonzero(valid_slide))
        total_slide_force = float(np.sum(c_force[valid_slide])) if n_valid_slide_contacts > 0 else 0.0
        if n_valid_slide_contacts > 0 and total_slide_force > 0.0:
            mean_feet_slide = float(np.sum(c_force[valid_slide] * c_slip[valid_slide]) / total_slide_force)
        else:
            mean_feet_slide = None

        # Metric 5: mean_action_rate = mean(sum((a_t - a_{t-1})^2)).
        actions = pol["action"]
        if len(actions) >= 2:
            diffs = actions[1:] - actions[:-1]
            mean_action_rate = float(np.mean(np.sum(diffs * diffs, axis=1)))
        else:
            mean_action_rate = None

        # Metric 6: peak_torque_ratio = max(|applied_torque| / URDF_torque_limit) over all joints & accepted steps.
        if n_acc > 0:
            abs_torques = np.abs(p["torque_applied_nm"][:n_acc])
            urdf_ratios = abs_torques / urdf_limits[None, :]
            flat_idx = int(np.argmax(urdf_ratios))
            peak_step, peak_joint_idx = divmod(flat_idx, urdf_ratios.shape[1])
            peak_torque_ratio = float(urdf_ratios[peak_step, peak_joint_idx])
            peak_torque_joint = str(p["joint_names"][peak_joint_idx])
            peak_edu_torque_ratio = float(np.max(abs_torques / edu_limits[None, :]))
        else:
            peak_torque_ratio = None
            peak_torque_joint = None
            peak_edu_torque_ratio = None

        # Metric 7: termination_reason in {complete, fall, course_exit, hardware_limit, deadline, runtime_error}.
        if completion == 1:
            termination_reason = "complete"
        elif (not hw_within_limits) or raw_outcome == "hardware_limit_exceeded":
            termination_reason = "hardware_limit"
        elif raw_outcome == "fall":
            termination_reason = "fall"
        elif raw_outcome == "course_exit":
            termination_reason = "course_exit"
        elif raw_outcome in ("runtime_error", "invalid"):
            termination_reason = "runtime_error"
        else:
            termination_reason = "deadline"

        assert termination_reason in VALID_TERMINATION_REASONS

        return {
            "model": model_name,
            "panel": episode_spec["panel"],
            "episode_id": episode_spec["episode_id"],
            "seed": int(episode_spec["seed"]),
            "course": episode_spec["course"],
            "step_height_cm": episode_spec["step_height_cm"],
            "step_depth_cm": episode_spec["step_depth_cm"],
            "expected_steps": expected_steps,
            "perturbation": episode_spec["perturbation"],
            # 7 core physical metrics
            "completion": completion,
            "pass_rate": pass_rate,
            "edge_violation_rate": edge_violation_rate,
            "mean_feet_slide": mean_feet_slide,
            "mean_action_rate": mean_action_rate,
            "peak_torque_ratio": peak_torque_ratio,
            "termination_reason": termination_reason,
            # provenance and diagnostics
            "passed_steps": int(passed_steps),
            "strict_hold_ticks": int(strict_hold_ticks),
            "sim_time_s": float(result["sim_time_s"]),
            "effective_friction_min": eff_fric_min,
            "effective_friction_max": eff_fric_max,
            "depth_delay_exposures": int(manifest.get("depth_delay_exposures", 0)),
            "raw_outcome": raw_outcome,
            "error_message": None,
            "diagnostics": {
                "accepted_steps": n_acc,
                "candidate_steps": int(len(accepted)),
                "inferences": int(len(actions)),
                "support_threshold_n": float(threshold_n),
                "ascent_levels": ascent_levels,
                "descent_levels": descent_levels,
                "upper_crossed": bool(upper_crossed) if terrain_kind == "stairs_up_down" else None,
                "strict_hold_s": float(strict_hold_ticks * dt),
                "hardware_within_limits": bool(hw_within_limits),
                "n_tread_support_samples": n_tread_support_samples,
                "n_edge_violations": n_edge_violations,
                "n_contact_point_edge_violations": n_contact_point_violations,
                "contact_point_edge_violation_rate": (
                    float(n_contact_point_violations) / float(n_tread_support_samples)
                    if n_tread_support_samples > 0
                    else None
                ),
                "n_valid_slide_contacts": n_valid_slide_contacts,
                "peak_torque_joint": peak_torque_joint,
                "peak_edu_torque_ratio": peak_edu_torque_ratio,
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("--matrix", type=Path, default=BASE / "eval_matrix.json")
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--write", action="store_true", help="write metrics.json into episode_dir")
    args = parser.parse_args()

    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    ep = next(e for e in matrix["episodes"] if e["episode_id"] == args.episode_id)
    metrics = evaluate_episode(args.episode_dir, ep, args.model_name)
    text = json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.write:
        (args.episode_dir / "metrics.json").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
