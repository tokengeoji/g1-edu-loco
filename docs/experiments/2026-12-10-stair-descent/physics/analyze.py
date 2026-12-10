# Author: Codex (IIC)
"""Measure ordered descent, landing load and rejected joint candidates from guarded traces."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
PREP = EXPERIMENTS / "2026-12-10-stair-rl-prep"
sys.path.insert(0, str(PREP / "reward"))
from replay import supported_levels  # same ordered 40 ms rule used in the ascent study

SIDES = ("left", "right")
HEIGHTS_MM = (50, 55, 60, 65, 70, 75, 100, 120, 150)
SEEDS = tuple(range(1000, 1010))


def load(path):
    return json.loads(path.read_text())


def write_csv(output, name, rows, empty_fields=()):
    with (output / name).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys() if rows else empty_fields,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if indices.size else None


def front_sole_x(physics, feet):
    """Front of the actual four collision spheres per foot in world x after integration."""
    local = np.array([[s["pos_local_m"] for s in sole] for sole in feet])
    radii = np.array([[s["size_m"][0] for s in sole] for sole in feet])
    quat = physics["body_quat_wxyz"][:, 1:, None]
    twice_cross = 2 * np.cross(quat[..., 1:], local)
    offset = local + quat[..., :1]*twice_cross + np.cross(quat[..., 1:], twice_cross)
    return (physics["body_xyz_m"][:, 1:, None, 0] + offset[..., 0] + radii).max(axis=-1)


def surface_loads(p, accepted_count, names):
    """Per accepted solver step, named surface and foot, with slip weighted by normal force."""
    steps = p["contact_step"]
    feet = p["contact_foot"]
    surfaces = p["contact_terrain_geom"]
    normal = p["contact_wrench_local"][:, 0]
    good = ((steps < accepted_count) & (feet >= 0) & (surfaces >= 0)
            & (p["contact_dist_m"] <= 0) & (normal > 0))
    geom_ids = [list(p["geom_names"]).index(name) for name in names]
    mapping = np.full(len(p["geom_names"]), -1)
    mapping[geom_ids] = np.arange(len(geom_ids))
    mask = good & (mapping[surfaces] >= 0) & p["contact_top"]
    shape = (accepted_count, len(names), 2)
    force = np.zeros(shape)
    slip_force = np.zeros(shape)
    indices = steps[mask], mapping[surfaces[mask]], feet[mask]
    np.add.at(force, indices, normal[mask])
    np.add.at(slip_force, indices, normal[mask] * p["contact_slip_speed_m_s"][mask])
    speed = np.divide(slip_force, force, out=np.zeros_like(force), where=force > 0)
    side_mask = good & (mapping[surfaces] >= 0) & ~p["contact_top"]
    edge_load = np.bincount(steps[side_mask], weights=normal[side_mask], minlength=accepted_count)
    return geom_ids, force, speed, mask, edge_load


def contact_events(base, p, names, ids, force, slip, contact_mask, dt, weight):
    events = []
    for level, name in enumerate(names):
        if not name.startswith("iic_tread_") and name != "iic_landing":
            continue
        for foot, side in enumerate(SIDES):
            f = force[:, level, foot]
            i = first(f > 0)
            if i is None:
                continue
            # A lower-surface first contact happens after at least one accepted upper-approach step.
            assert i > 0
            m = (contact_mask & (p["contact_step"] == i) & (p["contact_foot"] == foot)
                 & (p["contact_terrain_geom"] == ids[level]))
            points = p["contact_pos_m"][m]
            loads = p["contact_wrench_local"][m, 0]
            xyz = p["body_xyz_m"][i-1, foot+1]
            twist = p["body_twist_world"][i-1, foot+1]
            point_velocity = twist[3:] + np.cross(twist[:3], points - xyz)
            mean_vz = np.average(point_velocity[:, 2], weights=loads)
            assert np.isclose(loads.sum(), f[i])
            spell_end = first(f[i:] == 0)
            spell = spell_end if spell_end is not None else len(f) - i
            row = dict(**base, surface=name, foot=side, physics_step=i,
                       inference_id=p["inference_id"][i], contact_pre_s=p["time_pre_s"][i],
                       torso_vz_pre_m_s=p["body_twist_world"][i-1, 0, 5],
                       foot_link_vz_pre_m_s=twist[5], contact_point_vz_pre_m_s=mean_vz,
                       force_first_n=f[i], initial_load_spell_ms=1000*spell*dt)
            for ms in (40, 100):
                ticks = round(ms / (1000*dt))
                actual = f[i:i+ticks]
                window = slice(i, i+ticks)
                row[f"available_{ms}_ms"] = 1000*len(actual)*dt
                full = len(actual) == ticks
                row[f"peak_{ms}_ms_bw"] = actual.max()/weight if full else None
                row[f"impulse_{ms}_ms_ns"] = actual.sum()*dt if full else None
                row[f"loaded_slip_{ms}_ms_m"] = (
                    np.sum(slip[window, level, foot][actual >= .10*weight])*dt if full else None)
            events.append(row)
    return sorted(events, key=lambda e: (e["physics_step"], e["surface"], e["foot"]))


def violation_rows(folder, p, base, c, pol, n, event_s):
    if not (folder / "rejected_step.json").is_file():
        return []
    rejection = load(folder / "rejected_step.json")
    assert rejection["physics_step"] == n and not p["accepted"][n]
    i = int(p["inference_id"][n])
    assert i == rejection["inference_id"] == pol["inference_id"][i] == c["inference_id"][i]
    np.testing.assert_array_equal(p["joint_names"], c["joint_names"])
    rows = []
    upper_id = list(p["geom_names"]).index("iic_upper_approach")
    edge = load(folder / "terrain.json")["design"]["start_x_m"]
    upper = ((p["contact_step"] == n-1) & (p["contact_terrain_geom"] == upper_id)
             & p["contact_top"] & (p["contact_dist_m"] <= 0) & (p["contact_wrench_local"][:,0] > 0))
    for v in rejection["violations"]:
        j = v["index"]
        assert p["joint_names"][j] == v["joint"]
        assert v["value"] == p[v["field"]][n, j]
        supporting = {}
        for foot, name in enumerate(SIDES):
            sel = upper & (p["contact_foot"] == foot)
            supporting[f"last_accepted_{name}_upper_force_n"] = p["contact_wrench_local"][sel,0].sum()
            supporting[f"last_accepted_{name}_loaded_distance_to_lip_m"] = (
                edge - p["contact_pos_m"][sel,0].max() if sel.any() else None)
        rows.append(dict(**base, physics_step=n, inference_id=i, rejected_post_s=p["time_post_s"][n],
                         last_accepted_s=p["time_pre_s"][n], active_policy_s=pol["time_s"][i],
                         first_lower_load_pre_s=event_s,
                         frame_ids=" ".join(map(str, pol["frame_id"][i])),
                         exposures_s=" ".join(f"{x:.3f}" for x in pol["exposure_s"][i]),
                         body_history_l2=np.linalg.norm(pol["body_history"][i]),
                         depth_features_l2=np.linalg.norm(pol["embedding"][i]), field=v["field"],
                         joint=v["joint"], index=j, value=v["value"], lower=v["lower"],
                         upper=v["upper"], excess=v["excess"], raw_action=pol["action"][i,j],
                         raw_mapped_target_rad=c["mapped_target_rad"][i,j],
                         applied_target_rad=c["applied_target_rad"][i,j],
                         position_clipped=int(c["position_clip_mask"][i,j]),
                         rate_clipped=int(c["rate_clip_mask"][i,j]),
                         q_pre_rad=p["q_pre_rad"][n,j], dq_pre_rad_s=p["dq_pre_rad_s"][n,j],
                         q_candidate_rad=p["q_post_rad"][n,j], dq_candidate_rad_s=p["dq_post_rad_s"][n,j],
                         requested_nm=p["torque_requested_nm"][n,j], applied_nm=p["torque_applied_nm"][n,j],
                         actual_nm=p["torque_actual_nm"][n,j], **supporting))
    return rows


def examine(folder, model):
    meta, result = (load(folder / filename) for filename in ("manifest.json", "result.json"))
    course = result["course"]
    with np.load(folder / "physics_steps.npz") as data:
        p = {key: data[key] for key in data.files}
    n, dt = int(p["accepted"].sum()), meta["physics_dt_s"]
    assert n == meta["accepted_steps"] and meta["status"] == "COMPLETE"
    assert str(p["episode_id"]) == folder.name == meta["run_id"]
    assert course["terrain"] == "stairs_down" and n > 0 and dt == .002
    np.testing.assert_array_equal(p["accepted"], np.arange(len(p["accepted"])) < n)
    assert len(p["accepted"]) - n == int(result["outcome"] == "hardware_limit_exceeded")
    np.testing.assert_allclose(p["time_pre_s"][1:], p["time_post_s"][:-1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(p["time_post_s"][n-1], result["sim_time_s"], atol=1e-8, rtol=0)
    assert list(p["body_names"]) == ["torso_link", "left_ankle_roll_link", "right_ankle_roll_link"]
    base = dict(run_id=folder.name, height_mm=round(abs(course["riser_height_m"])*1000), seed=meta["seed"])
    weight = model["model_total_mass_kg"]*np.linalg.norm(meta["gravity_m_s2"])
    levels = course["step_count"]
    names = ["iic_upper_approach"] + [f"iic_tread_{k}" for k in range(1, levels+1)] + ["iic_landing", "iic_floor"]
    ids, force, slip, mask, side_force = surface_loads(p, n, names)
    events = contact_events(base, p, names, ids, force, slip, mask, dt, weight)
    route_force = force[:, 1:levels+1].copy()
    route_force[:, -1] += force[:, -2]
    milestones = supported_levels(route_force, weight, .1, round(.04/dt))
    assert len(milestones) == result["descent_ordered_levels"]
    assert np.isclose(.1 * weight, result["descent_support_threshold_n"])
    assert round(.04/dt) == result["descent_support_min_steps"]
    row = dict(**base, initial_y_m=meta["initial_y_m"], outcome=result["outcome"], accepted_steps=n,
               rejected_candidates=len(p["accepted"])-n, last_accepted_s=p["time_post_s"][n-1],
               final_torso_x_m=p["body_xyz_m"][n-1, 0, 0], final_torso_z_m=p["body_xyz_m"][n-1, 0, 2])
    soles = [sorted((g for g in model["foot_geoms"] if g["link"].startswith(side)), key=lambda g:g["geom_id"])
             for side in SIDES]
    toe_x = front_sole_x(p, soles)[:n].max(axis=1)
    i = first(toe_x >= course["start_x_m"])
    row["first_forefoot_edge_post_s"] = p["time_post_s"][i] if i is not None else None
    for k in range(levels):
        i = first(np.any(route_force[:, k] > 0, axis=1))
        row[f"step{k+1}_first_load_pre_s"] = p["time_pre_s"][i] if i is not None else None
        row[f"step{k+1}_ordered_ready_post_s"] = p["time_post_s"][milestones[k]] if k < len(milestones) else None
    row["ordered_levels"] = len(milestones)
    row["first_lower_surface"] = events[0]["surface"] if events else None
    row["first_lower_foot"] = events[0]["foot"] if events else None
    event_s = events[0]["contact_pre_s"] if events else None
    row["first_lower_load_pre_s"] = event_s
    for key in ("torso_vz_pre_m_s", "foot_link_vz_pre_m_s", "contact_point_vz_pre_m_s",
                "peak_40_ms_bw", "impulse_40_ms_ns", "loaded_slip_40_ms_m"):
        row[f"first_lower_{key}"] = events[0][key] if events else None
    row["first_lower_side_contact_pre_s"] = None
    lower_ids = ids[1:levels+1] + [ids[-2]]
    riser_mask = (p["accepted"][p["contact_step"]] & (p["contact_foot"] >= 0)
                  & np.isin(p["contact_terrain_geom"], lower_ids) & ~p["contact_top"]
                  & (p["contact_dist_m"] <= 0) & (p["contact_wrench_local"][:,0] > 0))
    if riser_mask.any():
        row["first_lower_side_contact_pre_s"] = p["time_pre_s"][p["contact_step"][riser_mask].min()]
    row["max_all_surface_side_force_n"] = side_force.max()
    row["all_surface_side_impulse_ns"] = side_force.sum()*dt
    row["min_torso_world_vz_m_s"] = p["body_twist_world"][:n,0,5].min()
    below = first(np.any(force[:, -1] > 0, axis=1))
    row["first_outside_floor_load_pre_s"] = p["time_pre_s"][below] if below is not None else None
    row.update(first_floor_x_m=None, first_floor_y_m=None)
    if below is None:
        assert result["descent_floor_contact_pre_s"] is None
    else:
        assert np.isclose(row["first_outside_floor_load_pre_s"], result["descent_floor_contact_pre_s"])
        sel = mask & (p["contact_step"] == below) & (p["contact_terrain_geom"] == ids[-1])
        point = np.average(p["contact_pos_m"][sel], axis=0, weights=p["contact_wrench_local"][sel,0])
        row.update(first_floor_x_m=point[0], first_floor_y_m=point[1])
    row["finish_zone_arrival_s"] = result.get("landing_first_reached_s")
    row["final_hold_s_50hz"] = result.get("continuous_stopped_s")
    row["ordered_stop"] = int(len(milestones) == levels and row["final_hold_s_50hz"] >= 1. - 1e-9 and below is None)
    assert bool(row["ordered_stop"]) == (result["outcome"] == "landing_stabilized")
    row["terminal_phase"] = ("after_finish_zone" if row["finish_zone_arrival_s"] is not None
                             else f"after_{len(milestones)}_ordered_steps" if event_s is not None
                             else "before_first_lower_load")
    row["time_after_first_lower_load_s"] = row["last_accepted_s"] - event_s if event_s is not None else None
    for field in ("final_hold_both_loaded_ms", "final_hold_torso_peak_xy_m_s"):
        row[field] = None
    if result["outcome"] in ("landing_stabilized", "incomplete_descent"):
        tail = slice(n-round(1/dt), n)
        assert n >= round(1/dt)
        row["final_hold_both_loaded_ms"] = (force[tail, -2] > 0).all(axis=1).sum()*dt*1000
        row["final_hold_torso_peak_xy_m_s"] = np.linalg.norm(p["body_twist_world"][tail, 0, 3:5], axis=1).max()
    with np.load(folder / "commands.npz") as c, np.load(folder / "policy_steps.npz") as pol:
        violations = violation_rows(folder, p, base, c, pol, n, event_s)
        final_inf = int(p["inference_id"][-1])
        row["terminal_inference_id"] = final_inf
        row["terminal_frame_id"] = pol["frame_id"][final_inf, -1]
        row["terminal_policy_s"] = pol["time_s"][final_inf]
        row["terminal_vx_cmd_m_s"] = c["velocity_command"][final_inf, 0]
        if row["finish_zone_arrival_s"] is not None:
            after_arrival = c["time_s"] >= row["finish_zone_arrival_s"] - 1e-9
            assert np.all(c["velocity_command"][after_arrival] == 0)
    row["joint_violations"] = " ".join(v["joint"] for v in violations)
    row["field_violations"] = " ".join(v["field"] for v in violations)
    if violations:
        assert len(p["accepted"]) == n+1
    return row, events, violations


def summarize(rows):
    summaries = []
    for h in HEIGHTS_MM:
        group = [r for r in rows if r["height_mm"] == h]
        counts = Counter(r["outcome"] for r in group)
        info = dict(height_mm=h, valid_n=len(group), landing_stabilized=counts["landing_stabilized"],
                    ordered_stop=sum(r["ordered_stop"] for r in group), guard=counts["hardware_limit_exceeded"],
                    fall=counts["fall"], timeout=counts["time_limit"],
                    course_exit=counts["course_exit"], incomplete_descent=counts["incomplete_descent"],
                    finish_zone_n=sum(r["finish_zone_arrival_s"] is not None for r in group),
                    outside_floor_n=sum(r["first_outside_floor_load_pre_s"] is not None for r in group))
        for level in range(1, 5):
            info[f"step{level}_loaded_n"] = sum(r[f"step{level}_first_load_pre_s"] is not None for r in group)
            info[f"step{level}_ordered_n"] = sum(r["ordered_levels"] >= level for r in group)
        assert sum(counts.values()) == (info["ordered_stop"] + info["guard"] + info["fall"]
                                         + info["timeout"] + info["course_exit"] + info["incomplete_descent"])
        for key in ("first_lower_foot_link_vz_pre_m_s", "first_lower_contact_point_vz_pre_m_s",
                    "first_lower_torso_vz_pre_m_s","first_lower_peak_40_ms_bw", "first_lower_impulse_40_ms_ns",
                    "first_lower_loaded_slip_40_ms_m"):
            values = [r[key] for r in group if r[key] is not None]
            info[f"{key}_n"] = len(values)
            info[f"{key}_median"] = np.median(values) if values else None
        summaries.append(info)
    return summaries


def plot(rows, conditions, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (stages, impacts) = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    heights = np.array(HEIGHTS_MM) / 10
    for field, label, marker in (("step1_loaded_n", "First lower tread loaded", "o"),
                                 ("step4_ordered_n", "Four alternating supports", "s"),
                                 ("ordered_stop", "Four supports + bottom stop", "^")):
        stages.plot(heights, [r[field] for r in conditions], marker=marker, label=label)
    stages.set(xlabel="Drop per step (cm)", ylabel="Episodes out of 10", ylim=(-.4, 10.5),
               title="Descent across four steps")
    stages.legend(fontsize=9)
    for mm in HEIGHTS_MM:
        group = [r for r in rows if r["height_mm"] == mm and r["first_lower_peak_40_ms_bw"] is not None]
        if group:
            impacts.scatter([r["first_lower_contact_point_vz_pre_m_s"] for r in group],
                            [r["first_lower_peak_40_ms_bw"] for r in group],
                            label=f"{mm/10:g} cm (n={len(group)})", s=24, alpha=.8)
    impacts.set(xlabel="Contact point vertical velocity before load (m/s, up positive)",
                ylabel="Peak normal force in first 40 ms / bodyweight",
                title="First lower tread, complete 40 ms windows only")
    impacts.legend(ncol=2, fontsize=8)
    for ax in (stages, impacts):
        ax.grid(True, linewidth=.5, alpha=.35)
    fig.savefig(output / "descent-physics.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path, help="descent directory containing down-h*-s* episodes")
    parser.add_argument("output", type=Path, help="existing directory for new CSVs")
    args = parser.parse_args()
    model = load(EXPERIMENTS / "2026-12-09-hiking-reproduction/hardware-model.json")
    rows, events, violations = [], [], []
    for mm in HEIGHTS_MM:
        for seed in SEEDS:
            folder = args.matrix / f"down-h{mm:03d}-s{seed}"
            row, ev, bad = examine(folder, model)
            assert row["seed"] == seed and row["height_mm"] == mm
            rows.append(row)
            events.extend(ev)
            violations.extend(bad)
    assert len({r["run_id"] for r in rows}) == len(rows)
    for seed in SEEDS:
        assert len({r["initial_y_m"] for r in rows if r["seed"] == seed}) == 1
    write_csv(args.output, "trials.csv", rows)
    write_csv(args.output, "first-contacts.csv", events, ["run_id", "height_mm", "seed", "surface", "foot"])
    write_csv(args.output, "violations.csv", violations, ["run_id", "height_mm", "seed","joint","field"])
    conditions = summarize(rows)
    write_csv(args.output, "conditions.csv", conditions)
    plot(rows, conditions, args.output)


if __name__ == "__main__":
    main()
