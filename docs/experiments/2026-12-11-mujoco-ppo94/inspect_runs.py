# Author: Codex (IIC)
"""Audit three recorded, fixed-policy MuJoCo flights using only accepted contact intervals."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

SOURCE = Path(os.environ.get("G1_SIM_REPO", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(SOURCE))
from simulation.policy.check_continuous import level_times
from simulation.policy.check_episode import validate


def read_json(path):
    return json.loads(path.read_text())


def contact_arrays(p, accepted):
    n = int(accepted.sum())
    step, feet, geoms = (p[k] for k in ("contact_step", "contact_foot", "contact_terrain_geom"))
    force = p["contact_wrench_local"][:, 0]
    valid = ((step < n) & (feet >= 0) & p["contact_top"] & (p["contact_dist_m"] <= 0.) & (force > 0.))
    names = list(p["geom_names"])
    slip = p["contact_slip_speed_m_s"]
    def surface(name):
        mask = valid & (geoms == names.index(name))
        loads, weighted_slips = np.zeros((2, n, 2))
        np.add.at(loads, (step[mask], feet[mask]), force[mask])
        np.add.at(weighted_slips, (step[mask], feet[mask]), force[mask] * slip[mask])
        return np.stack((loads, weighted_slips))
    return surface


def audit_flight(p, names, flush, allowed, minimum_n, minimum_ticks, surface):
    forces = [surface(name) for name in names]
    forces[-1] += surface(flush)
    end_times = p["time_post_s"][:len(allowed)]
    first_step = np.flatnonzero((forces[0][0] > 0).any(axis=1) & allowed)
    first_contact = None
    if len(first_step):
        index = int(first_step[0])
        first_contact = dict(time_pre_s=float(p["time_pre_s"][index]),
                             force_left_right_n=forces[0][0, index].tolist())
    def measure(restrict_slip):
        loads = [np.where(row[1] <= .20 * row[0], row[0], 0.) if restrict_slip else row[0] for row in forces]
        times = level_times(loads, allowed, minimum_ticks, minimum_n, end_times)
        return dict(levels=sum(any(t is not None for t in row) for row in times), left_right_seconds=times)
    return dict(first_positive_top_contact_on_first_tread=first_contact,
                load_only=measure(False), load_and_slip=measure(True))


def joint_failure(folder, p, cmd, actions, index):
    rejected = read_json(folder / "rejected_step.json")
    assert rejected["physics_step"] == index and rejected["accepted"] is False
    action_id = int(p["inference_id"][index])
    values = []
    for violation in rejected["violations"]:
        j = int(violation["index"])
        assert str(p["joint_names"][j]) == violation["joint"]
        value = float(p[violation["field"]][index, j])
        if not np.isfinite(value):
            assert violation["value"] is None
        else:
            assert value == violation["value"] and not violation["lower"] <= value <= violation["upper"]
        values.append(dict(**violation, raw_action=float(actions[action_id, j]),
            target_before_limits_rad=float(cmd["mapped_target_rad"][action_id, j]),
            applied_target_rad=float(cmd["applied_target_rad"][action_id, j]),
            q_before_rad=float(p["q_pre_rad"][index, j]), dq_before_rad_s=float(p["dq_pre_rad_s"][index, j]),
            requested_torque_nm=float(p["torque_requested_nm"][index, j]),
            applied_torque_nm=float(p["torque_applied_nm"][index, j])))
    return dict(time_s=rejected["candidate_sim_s"], last_accepted_s=rejected["last_accepted_sim_s"],
                policy_inference_id=action_id, rejected_violations=values)


def audit(folder, threshold, down_manifest):
    checks = validate(folder)
    result = read_json(folder / "result.json")
    manifest = read_json(folder / "manifest.json")
    assert manifest["xml_sha256"] == down_manifest["xml_sha256"]
    assert manifest["gravity_m_s2"] == down_manifest["gravity_m_s2"]
    course = result["course"]
    direction = {"stairs": "up", "stairs_down": "down", "stairs_up_down": "continuous"}[result["terrain"]]
    count = course["step_count"]
    with np.load(folder / "physics_steps.npz") as p, np.load(folder / "commands.npz") as cmd, np.load(folder / "policy_steps.npz") as policy:
        ok = p["accepted"]
        accepted = int(ok.sum())
        assert accepted > 0 and ok[:accepted].all() and not ok[accepted:].any()
        surface = contact_arrays(p, ok)
        pre = p["time_pre_s"][:accepted]
        pos = p["body_xyz_m"][:accepted, 0]
        allowed = np.ones(accepted, bool)
        evidence = {}
        side_exit = np.flatnonzero(np.abs(pos[:, 1]) >= course["width_m"] / 2.)
        first_side_exit_s = float(p["time_post_s"][side_exit[0]]) if len(side_exit) else None
        if direction != "up":
            floor = np.flatnonzero(surface("iic_floor")[0].any(axis=1))
            if len(floor) and direction == "continuous":
                allowed[floor[0]:] = False
            if result["outcome"] == "course_exit" and len(floor):
                ix = int(floor[0])
                evidence = dict(time_s=float(pre[ix]), floor_left_right_force_n=surface("iic_floor")[0, ix].tolist())
                hit = ((p["contact_step"] == ix) & (p["contact_terrain_geom"] == list(p["geom_names"]).index("iic_floor"))
                       & (p["contact_foot"] >= 0) & (p["contact_dist_m"] <= 0.) & p["contact_top"]
                       & (p["contact_wrench_local"][:, 0] > 0.))
                evidence["floor_contact_xyz_m"] = p["contact_pos_m"][hit].tolist()
        # Each solver load describes an interval that starts at the preceding accepted post-state.
        # This stricter diagnostic reports a necessary subset of Isaac's full arrival conditions.
        # Interval zero starts on the approach, so it cannot be in the final landing zone.
        positions_pre = np.roll(pos, 1, axis=0)
        v_pre = np.roll(p["body_twist_world"][:accepted, 0, 3:], 1, axis=0)
        q_pre = np.roll(p["body_quat_wxyz"][:accepted, 0], 1, axis=0)
        upright_pre = 1. - 2.*(q_pre[:, 1]**2 + q_pre[:, 2]**2)
        commands = cmd["velocity_command"][p["inference_id"][:accepted]]
        in_zone = ((positions_pre[:, 0] >= course["finish_x_m"]) & (positions_pre[:, 0] <= course["landing_end_x_m"])
                   & (np.abs(positions_pre[:, 1]) < course["width_m"] / 2.)
                   & (positions_pre[:, 2] > course["landing_z_m"] + .5) & (upright_pre > .8))
        strict_hold = (in_zone & (commands == 0.).all(axis=1) & (np.linalg.norm(v_pre, axis=1) <= .1)
                       & (surface("iic_landing")[0] >= threshold).all(axis=1))
        strict_hold[0] = False
        edges = np.flatnonzero(np.diff(np.r_[False, strict_hold, False]))
        longest = int(np.diff(edges.reshape(-1, 2), axis=1).max()) if len(edges) else 0
        full = result.get("continuous_course", {})
        crossing = full.get("upper_crossed_s")
        upper = full.get("upper_support_s")
        flights = {}
        duration = round(.040 / manifest["physics_dt_s"])
        if direction != "down":
            eligible = allowed if crossing is None else allowed & (pre <= crossing + 1e-9)
            names = [f"iic_tread_{i+1}" for i in range(count)]
            flush = "iic_upper_platform" if direction == "continuous" else "iic_landing"
            flights["up"] = audit_flight(p, names, flush, eligible, threshold, duration, surface)
        if direction != "up":
            eligible = allowed
            prefix = "iic_tread"
            if direction == "continuous":
                eligible = allowed & (pre >= upper - 1e-9) if upper is not None else np.zeros_like(allowed)
                prefix = "iic_down_tread"
            names = [f"{prefix}_{i+1}" for i in range(count)]
            flights["down"] = audit_flight(p, names, "iic_landing", eligible, threshold, duration, surface)
            reported = full["descent_ordered_levels"] if full else result["descent_ordered_levels"]
            assert flights["down"]["load_only"]["levels"] == reported
        if full:
            assert flights["up"]["load_only"]["levels"] == full["ascent_ordered_levels"]
        if result["outcome"] == "hardware_limit_exceeded":
            evidence = joint_failure(folder, p, cmd, policy["action"], accepted)
        if result["outcome"] == "fall":
            q = p["body_quat_wxyz"][accepted-1, 0]
            evidence = dict(time_s=float(p["time_post_s"][accepted-1]), torso_xyz_m=pos[-1].tolist(),
                            torso_upright=float(1.-2.*(q[1]**2+q[2]**2)))
    return dict(run_id=manifest["run_id"], terrain=result["terrain"], step_height_m=course["riser_height_m"],
                step_count=count, going_m=course["going_m"], validation=checks, outcome=result["outcome"],
                last_accepted_sim_s=result["sim_time_s"], max_forward_progress_m=result["max_progress_x_m"],
                last_torso_xyz_m=pos[-1].tolist(), upper_platform_supported_s=upper, upper_platform_crossed_s=crossing,
                landing_first_reached_s=result.get("landing_first_reached_s"), terminal_hold_s=result.get("continuous_stopped_s"),
                longest_500hz_landing_hold_subset_s=longest * manifest["physics_dt_s"],
                first_torso_outside_width_s=first_side_exit_s,
                support_threshold_n=threshold, support_duration_ticks=duration, flights=flights,
                direct_termination_evidence=evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.directory
    episodes = root / "episodes"
    down = read_json(episodes / "down" / "result.json")
    down_manifest = read_json(episodes / "down" / "manifest.json")
    threshold = down["descent_support_threshold_n"]
    rows = [audit(episodes / kind, threshold, down_manifest) for kind in ("up", "down", "continuous")]
    report = dict(definitions=dict(
        load_only="Positive sole normal forces on tread tops, >=10% of model weight for 40 ms, alternating feet; flush destination top credited on final tread.",
        load_and_slip="Same support windows, also requiring force-weighted tangential point speed <=0.20 m/s on each foot. Diagnostic on MuJoCo traces; the full Isaac completion gate has additional tests.",
        longest_500hz_landing_hold_subset_s="Longest accepted run with 3-D torso speed <=0.10 m/s, both feet on landing each carrying >=10% of model weight, zero command, torso upright and inside arrival zone. A necessary subset of Isaac's full arrival test. Non-foot loads are not evaluated here.",
        timestamps="First qualifying support time per level and side, at accepted interval end. Null means no qualifying support.",
        terminal_hold_s="Duration reported by the MuJoCo course monitor; independent from the physics-tick support reconstruction."),
        episodes=rows)
    (root / "outcome-audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (root / "outcome-audit.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run_id","outcome","flight","levels_total","load_only_levels","load_and_slip_levels",
                         "last_accepted_s","max_progress_m","arrival_s","hold_s","first_rejected_joint"])
        for row in rows:
            violations = row["direct_termination_evidence"].get("rejected_violations", [])
            for flight, support in row["flights"].items():
                writer.writerow([row["run_id"],row["outcome"],flight,row["step_count"],support["load_only"]["levels"],
                    support["load_and_slip"]["levels"],row["last_accepted_sim_s"],row["max_forward_progress_m"],
                    row["landing_first_reached_s"],row["terminal_hold_s"],violations[0]["joint"] if violations else ""])
    print((root / "outcome-audit.csv").read_text())


if __name__ == "__main__":
    main()
