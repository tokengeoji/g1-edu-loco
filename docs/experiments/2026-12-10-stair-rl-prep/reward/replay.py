# Author: Codex (IIC)
"""Score archived accepted dynamics and terminal events with the proposed G1 stair reward."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "2026-12-09-hiking-reproduction/hardware-model.json"


def load(path):
    return json.loads(path.read_text())


def supported_levels(force, bodyweight_n, fraction, ticks):
    """Furthest ordered ascent with alternate feet and uninterrupted load on each level."""
    # Shape [accepted step, level, foot]. A credited path can end on either foot.
    # Arrival times from earlier levels must precede the next qualifying support interval.
    nsteps, nlevels, _ = force.shape
    previous = np.array([-1, -1])
    milestones = []
    for level in range(nlevels):
        arrivals = np.full(2, nsteps)
        for foot in range(2):
            supported = force[:, level, foot] >= fraction * bodyweight_n
            boundaries = np.diff(np.r_[False, supported, False].astype(int))
            starts = np.flatnonzero(boundaries == 1)
            stops = np.flatnonzero(boundaries == -1)
            eligible_start = np.maximum(starts, previous[1 - foot] + 1)
            ends = eligible_start[stops - eligible_start >= ticks] + ticks - 1
            if len(ends):
                arrivals[foot] = ends[0]
        if arrivals.min() == nsteps:
            break
        milestones.append(int(arrivals.min()))
        previous = arrivals
    return milestones


def score(episode, cfg, mass):
    meta, result = (load(episode / f) for f in ("manifest.json", "result.json"))
    course, dt = result["course"], meta["physics_dt_s"]
    assert meta["status"] == "COMPLETE" and meta["run_id"] == episode.name
    assert dt == cfg["physics_dt_s"] and meta["policy_dt_s"] == cfg["policy_dt_s"]
    weight = mass * np.linalg.norm(meta["gravity_m_s2"])
    nlevels = course["step_count"]
    with np.load(episode / "commands.npz") as command, np.load(episode / "physics_steps.npz") as physics:
        ok = physics["accepted"]
        n = np.count_nonzero(ok)
        assert np.array_equal(ok, np.arange(len(ok)) < n)
        clock = physics["time_pre_s"][ok]
        accepted_until = physics["time_post_s"][ok]
        assert np.array_equal(command["joint_names"], physics["joint_names"])
        ids = physics["inference_id"][ok]
        tor, quat = physics["body_xyz_m"][ok,0,:], physics["body_quat_wxyz"][ok,0,:]
        standing = (tor[:,2] >= .4) & (1 - 2 * (quat[:,1]**2 + quat[:,2]**2) >= .5)
        inside = np.abs(tor[:,1]) < course["width_m"]/2
        distance = (tor[:,0]-course["start_x_m"])/(course["finish_x_m"]-course["start_x_m"])
        frontier = np.clip(np.where(inside & standing, distance, 0.), 0., 1.).max(initial=0.)
        joints = command["upper_rad"] - command["lower_rad"]
        vmax = command["max_dq_rad_s"]
        clipped = abs(command["mapped_target_rad"] - command["applied_target_rad"]) / (vmax * meta["policy_dt_s"])
        clip_s = np.clip(clipped, 0., 1.).mean(axis=1)[ids].sum()*dt
        q_risk = 1 - physics["position_margin_rad"][ok] / (cfg["angle_margin_span_fraction"] * joints)
        v_risk = 1 - physics["velocity_margin_rad_s"][ok] / (cfg["speed_margin_fraction"] * vmax)
        risk = np.clip(np.maximum(q_risk,v_risk).max(axis=1), 0., 1.)
        steps, geom, foot = (physics[key] for key in ("contact_step", "contact_terrain_geom", "contact_foot"))
        normal = physics["contact_wrench_local"][:,0]
        loaded = (steps < n) & (foot >= 0) & (geom >= 0) & (physics["contact_dist_m"] <= 0.) & (normal > 0.)
        names = physics["geom_names"]
        levels = np.full(len(names), -1)
        for k in range(nlevels):
            levels[list(names).index(f"iic_tread_{k+1}")] = k
        landing = list(names).index("iic_landing")
        # Landing and final tread represent the same physical elevation.
        levels[landing] = nlevels - 1
        stairs = (geom >= 0) & (levels[geom] >= 0)
        top = physics["contact_top"]
        side = loaded & stairs & ~top & (geom != landing)
        riser_impulse = normal[side].sum()*dt/weight
        select = loaded & stairs & top
        force = np.zeros((n,nlevels,2))
        np.add.at(force, (steps[select], levels[geom[select]], foot[select]), normal[select])
        totals = force.sum(axis=1)
        speed = np.zeros_like(totals)
        np.add.at(speed, (steps[select],foot[select]), normal[select]*physics["contact_slip_speed_m_s"][select])
        slip = np.divide(speed, totals, out=np.zeros_like(totals), where=totals > 0)
        slip_m = slip[totals >= cfg["support_min_bodyweight_fraction"]*weight].sum()*dt
    milestones = supported_levels(force, weight, cfg["support_min_bodyweight_fraction"], round(cfg["support_contiguous_s"]/dt))
    outcome = result["outcome"]
    assert outcome in ("landing_reached", "landing_stabilized", "hardware_limit_exceeded", "fall", "time_limit")
    terms = dict(frontier=frontier, stair_support=len(milestones)/nlevels,
                 landing=float(outcome in ("landing_reached", "landing_stabilized") or result.get("landing_first_reached_s") is not None),
                 hold=float(outcome == "landing_stabilized"), guard_or_fall=float(outcome in ("hardware_limit_exceeded", "fall")),
                 unfinished_timeout=float(outcome == "time_limit"), riser_impulse_bws=riser_impulse, top_slip_m=slip_m,
                 clip_s=clip_s, joint_risk_s=risk.sum()*dt, time_s=n*dt)
    assert terms.keys() == cfg["weights"].keys()
    weighted = {key:value*cfg["weights"][key] for key,value in terms.items()}
    terminal_keys = ("landing","hold","guard_or_fall","unfinished_timeout")
    return dict(run_id=episode.name, stage=episode.parent.name, outcome=outcome, rise_m=course["riser_height_m"],
                levels=nlevels, alternating_loaded_levels=len(milestones),
                milestone_contact_pre_s=" ".join(f"{clock[i]:.3f}" for i in milestones),
                milestone_ready_post_s=" ".join(f"{accepted_until[i]:.3f}" for i in milestones),
                milestone_inference_id=" ".join(str(ids[i]) for i in milestones),
                **terms, shaped_without_endpoint_terms=sum(v for k,v in weighted.items() if k not in terminal_keys),
                undiscounted_sum=sum(weighted.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    stages = list(args.matrix.glob("*/result.json")) or list(args.matrix.glob("*/*/result.json"))
    episodes = sorted(x.parent for x in stages)
    if not episodes:
        p.error("No LAB episodes")
    cfg, mass = load(HERE/"pilot.json"), load(MODEL)["model_total_mass_kg"]
    rows = [score(path, cfg, mass) for path in episodes]
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
