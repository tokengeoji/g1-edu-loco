#!/usr/bin/env python3
"""Read the eight-episode MuJoCo traces and audit U100 reporting without changing the evaluation."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "sim_to_sim"
MODELS = ("public_stair", "gpu0_u100", "gpu1_u100")
MARGIN = 0.015


def read(path):
    return json.loads(path.read_text())


def pressure_centers(p, terrain, weight):
    """Apply GPU0 update 100 edge sampling to MuJoCo forces. See stair_sequential.py at 83f19fb."""
    ids = p["inference_id"]
    first = np.r_[True, ids[1:] != ids[:-1]]
    accepted = p["accepted"]
    step, foot = p["contact_step"], p["contact_foot"]
    gid = p["contact_terrain_geom"]
    force = p["contact_wrench_local"][:, 0]
    pos = p["contact_pos_m"]
    valid = accepted[step] & (foot >= 0) & p["contact_top"] & (force > 0)
    supported = np.zeros((len(ids), 2), dtype=bool)
    edge = np.zeros_like(supported)
    for g in terrain["world_geoms"]:
        if not g["name"].startswith(("iic_tread_", "iic_down_tread_")):
            continue
        use = valid & (gid == g["id"])
        idx = (step[use], foot[use])
        load = np.zeros_like(supported, dtype=float)
        np.add.at(load, idx, force[use])
        good = load >= 0.1 * weight
        supported |= good
        for axis in (0, 1):
            moments = np.zeros_like(load)
            np.add.at(moments, idx, force[use] * pos[use, axis])
            center = moments[good] / load[good]
            x, radius = g["pos"][axis], g["size"][axis]
            edge[good] |= (center < x - radius + MARGIN) | (center > x + radius - MARGIN)
    counts = {}
    for hz, mask in [(500, accepted), (50, accepted & first)]:
        n = int(supported[mask].sum())
        k = int(edge[mask].sum())
        counts.update({f"cop_{hz}hz_count": k, f"cop_{hz}hz_supports": n,
                       f"cop_{hz}hz_rate": k / n if n else None})
    return counts


def braking(folder, p, threshold):
    """Time the zero-command transition and strict landing hold in the GPU0 ascent."""
    cfg = read(folder / "terrain.json")["design"]
    with np.load(folder / "commands.npz") as cmd:
        zero = (cmd["velocity_command"][p["inference_id"]] == 0).all(axis=1)
    stop = int(np.flatnonzero(zero[1:] & ~zero[:-1])[0] + 1)
    assert zero[stop:].all() and p["accepted"].all()
    t = p["time_pre_s"]
    with np.load(folder / "replay.npz") as replay:
        xyz = np.vstack((replay["initial_body_xyz_m"][0], p["body_xyz_m"][:-1, 0]))
        q = np.vstack((replay["initial_body_quat_wxyz"][0], p["body_quat_wxyz"][:-1, 0]))
    speed = np.r_[0., np.linalg.norm(p["body_twist_world"][:-1, 0, 3:], axis=1)]
    up = 1 - 2 * (q[:, 1]**2 + q[:, 2]**2)
    x, y, z = xyz.T
    inside = ((cfg["finish_x_m"] <= x) & (x <= cfg["landing_end_x_m"]) &
              (abs(y) < cfg["width_m"] / 2) & (z > cfg["landing_z_m"] + 0.5))
    foot, step, gid = p["contact_foot"], p["contact_step"], p["contact_terrain_geom"]
    force = p["contact_wrench_local"][:, 0]
    valid = (foot >= 0) & (gid >= 0) & (p["contact_dist_m"] <= 0) & p["contact_top"] & (force > 0)
    landing = valid & (gid == p["geom_names"].tolist().index("iic_landing"))
    loads = np.zeros((len(t), 2))
    np.add.at(loads, (step[landing], foot[landing]), force[landing])
    both = (loads >= threshold).all(axis=1)
    hold = inside & (up > 0.8) & both & zero & (speed <= 0.1) & (np.arange(len(t)) >= stop)
    intervals = np.flatnonzero(np.diff(np.r_[False, hold, False])).reshape(-1, 2)
    assert len(intervals) == 1
    start, end = intervals[0]
    assert end - start == read(folder / "metrics.json")["strict_hold_ticks"]
    floor = valid & (gid == p["geom_names"].tolist().index("iic_floor")) & (step >= stop)
    hit = int(step[floor].min())
    events = {"command_zero": stop, "hold_start": start, "hold_broken": end,
              "load_below_threshold": np.flatnonzero(~both & (t >= t[end]))[0],
              "torso_beyond_end": np.flatnonzero(x > cfg["landing_end_x_m"])[0],
              "floor_contact": hit}
    assert stop < start < end < events["load_below_threshold"] < events["torso_beyond_end"] < hit
    assert speed[end] > 0.1 and inside[end] and up[end] > 0.8 and both[end]
    return dict(
        events={label: dict(t_s=round(t[i], 3), torso_xyz_m=xyz[i].tolist(), speed_m_s=float(speed[i]),
                            up_z=float(up[i]), landing_load_n=loads[i].tolist()) for label, i in events.items()},
        forward_m=float(x[start] - x[stop]), lateral_m=float(y[start] - y[stop]),
        planar_displacement_m=float(np.linalg.norm(xyz[start, :2] - xyz[stop, :2])),
        planar_path_m=float(np.linalg.norm(np.diff(xyz[stop:start+1, :2], axis=0), axis=1).sum()),
        hold_ticks=int(end - start), threshold_n=threshold, landing_end_m=cfg["landing_end_x_m"],
        floor_foot_ids=sorted(set(foot[floor].tolist())), floor_contact_points_m=p["contact_pos_m"][floor].tolist(),
        sim_end_s=round(p["time_post_s"][-1], 3),
    )


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for model in MODELS:
        folder = ROOT / model
        with (folder / "summary.csv").open() as stream:
            episodes = list(csv.DictReader(stream))
        for episode in episodes:
            eid = episode["episode_id"]
            path = folder / "episodes" / eid
            metrics = read(path / "metrics.json")
            manifest = read(path / "manifest.json")
            assert manifest["physics_dt_s"] == 0.002 and manifest["policy_dt_s"] == 0.02
            d = metrics["diagnostics"]
            row = dict(model=model, episode_id=eid, termination=metrics["termination_reason"],
                       footprint_count=d["n_edge_violations"], footprint_supports=d["n_tread_support_samples"],
                       footprint_rate=metrics["edge_violation_rate"],
                       contact_point_rate=d["contact_point_edge_violation_rate"])
            with np.load(path / "physics_steps.npz") as p:
                row.update(pressure_centers(p, read(path / "terrain.json"), manifest["simulation_total_mass_kg"] * 9.81))
                if model == "gpu0_u100" and eid == "A_up_17x33_center":
                    events = braking(path, p, d["support_threshold_n"])
                    (OUT / "gpu0_stop.json").write_text(json.dumps(events, indent=2) + "\n")
            violations = []
            if row["termination"] == "hardware_limit":
                violations = read(path / "rejected_step.json")["violations"]
                assert violations
            row["rejected_fields"] = ",".join(v["field"] for v in violations)
            row["rejected_joints"] = ",".join(v["joint"] for v in violations)
            row["excess"] = ",".join(str(v["excess"]) for v in violations)
            rows.append(row)
    with (OUT / "edge_and_limits.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for model in MODELS:
        group = [r for r in rows if r["model"] == model]
        print(model, len(group), "episodes")
        for field in ("footprint_rate", "contact_point_rate", "cop_500hz_rate", "cop_50hz_rate"):
            values = [x[field] for x in group if x[field] is not None]
            print(f"  {field}: {np.mean(values):.2%} ({len(values)} defined)" if values else f"  {field}: NA")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
