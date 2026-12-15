# Author: Codex (IIC)
"""Replay a proposed finite-horizon course objective from the unchanged policy's actions."""
import argparse
import csv
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
DIRECTIONAL = HERE.parents[1] / "2026-12-10-stair-rl-prep/policy-comparison/reward"
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(DIRECTIONAL))
from score import MODEL, SIDES, approach_credit, load, open_gzip_text, ordered, terminal_credits
from simulation.policy.check_continuous import check_continuous

HORIZON = 24.
SUPPORT_PER_FLIGHT = 1.
PLATFORM_CROSSING = .25


def contact_data(physics, n, names):
    surface_ids = list(physics["geom_names"])
    geom = physics["contact_terrain_geom"]
    step, side = physics["contact_step"], physics["contact_foot"]
    normal = physics["contact_wrench_local"][:, 0]
    slip = physics["contact_slip_speed_m_s"]
    above = physics["contact_top"]
    valid = ((step < n) & (side >= 0) & (geom >= 0) & (physics["contact_dist_m"] <= 0.) & (normal > 0.))
    lookup = np.full(len(surface_ids), -1)
    lookup[[surface_ids.index(name) for name in names]] = np.arange(len(names))
    valid &= lookup[geom] >= 0
    top = valid & above
    force = np.zeros((n, len(names), 2))
    speed_force = np.zeros_like(force)
    dest = (step[top], lookup[geom[top]], side[top])
    np.add.at(force, dest, normal[top])
    np.add.at(speed_force, dest, slip[top] * normal[top])
    side_contacts = valid & ~above & np.isin(geom, [surface_ids.index(name) for name in names if "tread_" in name])
    riser = np.bincount(step[side_contacts], weights=normal[side_contacts], minlength=n)
    return force, speed_force, riser


def stable_levels(force, speed_force, span, flush, mask, weight, cfg):
    shaped = force[:, span].copy()
    numerator = speed_force[:, span].copy()
    shaped[:, -1] += force[:, flush]
    numerator[:, -1] += speed_force[:, flush]
    avg_speed = np.divide(numerator, shaped, out=np.zeros_like(shaped), where=shaped > 0.)
    shaped[~mask] = 0.
    return ordered(shaped, avg_speed, weight, cfg)[1]


def score_episode(folder, cfg, mass):
    meta = load(folder / "manifest.json")
    result = load(folder / "result.json")
    assert result["trace_status"] == meta["status"] == "COMPLETE" and meta["run_id"] == folder.name
    course, events = result["course"], result["continuous_course"]
    dt, period = cfg["physics_dt_s"], cfg["policy_dt_s"]
    assert (meta["physics_dt_s"], meta["policy_dt_s"], meta["duration_limit_s"]) == (dt, period, HORIZON)
    assert course["terrain"] == "stairs_up_down"
    weight = mass * np.linalg.norm(meta["gravity_m_s2"])
    threshold = weight * cfg["support_min_bodyweight_fraction"]
    np.testing.assert_allclose(events["support_threshold_n"], threshold, rtol=1e-10)
    k = course["step_count"]
    names = (["iic_approach"] + [f"iic_tread_{i+1}" for i in range(k)] + ["iic_upper_platform"]
             + [f"iic_down_tread_{i+1}" for i in range(k)] + ["iic_landing", "iic_floor"])
    platform, lower = k + 1, 2*k + 2
    with np.load(folder / "physics_steps.npz") as p, np.load(folder / "commands.npz") as cmd:
        check_continuous(result, p, cmd)
        ok = p["accepted"]
        n = int(ok.sum())
        np.testing.assert_array_equal(ok, np.arange(len(ok)) < n)
        assert n == meta["accepted_steps"] and len(ok) == meta["candidate_steps"]
        ids = p["inference_id"][:n]
        last = int(p["inference_id"][-1])
        times = cmd["time_s"]
        assert last + 1 == len(times) == meta["inferences"]
        force, speed_force, side_load = contact_data(p, n, names)
        eligible = ~force[:, -1].any(axis=1)
        t0, t1 = p["time_pre_s"][:n], p["time_post_s"][:n]
        cross_s = events["upper_crossed_s"]
        before_cross = eligible & ((t0 <= cross_s + 1e-10) if cross_s is not None else True)
        up = stable_levels(force, speed_force, slice(1, platform), platform, before_cross, weight, cfg)
        # Flight credit requires complete ascent and sustained upper support. A foot may land on
        # the first lower tread before the torso crosses the edge. Pay no descent bonus until both occur.
        # The evaluator records top load even while sliding. Shape only a 40 ms support
        # with limited tangential speed on the platform itself.
        slice_upper = force[:, platform:platform+1]
        upper_speed = np.divide(speed_force[:, platform:platform+1], slice_upper, out=np.zeros_like(slice_upper),
                                where=slice_upper > 0.)
        upper_stable = ordered(slice_upper, upper_speed, weight, cfg)[1]
        upper_mask = np.zeros(n, dtype=bool)
        crossing = None
        if len(up) == k and upper_stable:
            upper_mask = eligible & (t0 >= max(t1[up[-1]], t1[upper_stable[0]]) - 1e-10)
            if cross_s is not None:
                edge = int(np.flatnonzero(before_cross & (t0 >= cross_s - 1e-10))[0])
                # Each constituent event is already observed when this bonus is issued.
                if upper_stable[0] <= edge:
                    crossing = max(edge, up[-1])
        down = stable_levels(force, speed_force, slice(platform + 1, lower), lower, upper_mask, weight, cfg)
        step_support, plateau_credit = np.zeros(n), np.zeros(n)
        step_support[up] += SUPPORT_PER_FLIGHT / k
        if crossing is not None:
            plateau_credit[crossing] = PLATFORM_CROSSING
            np.add.at(step_support, np.maximum(np.asarray(down, dtype=int), crossing), SUPPORT_PER_FLIGHT / k)

        loads = force.sum(axis=1)
        speeds = np.divide(speed_force.sum(axis=1), loads, out=np.zeros_like(loads), where=loads > 0.)
        moving = np.flatnonzero(cmd["velocity_command"][ids, 0] > 0.)
        approach = np.zeros(n)
        if len(moving):
            approach = approach_credit(p["foot_contact"][:n], force[:, :2].sum(axis=1), p["body_xyz_m"][:n], moving[0],
                                      course["start_x_m"], threshold, round(cfg["swing_min_s"]/dt), cfg["swing_min_forward_m"])
        span, vmax = cmd["upper_rad"] - cmd["lower_rad"], cmd["max_dq_rad_s"]
        qr = 1. - p["position_margin_rad"][:n] / (cfg["angle_margin_span_fraction"] * span)
        vr = 1. - p["velocity_margin_rad_s"][:n] / (cfg["speed_margin_fraction"] * vmax)
        joint_risk = np.clip(np.maximum(qr, vr), 0., 1.)
        ankle = np.zeros((n, 2))
        joints = list(cmd["joint_names"])
        for side, label in enumerate(SIDES):
            axes = [joints.index(f"{label}_ankle_{axis}_joint") for axis in ("pitch", "roll")]
            ankle[:, side] = np.where(loads[:, side] >= threshold, joint_risk[:, axes].max(axis=1), 0.)
        clipping = np.abs(cmd["mapped_target_rad"] - cmd["applied_target_rad"]) / (vmax * period)
        raw = dict(approach=approach, support=step_support, platform=plateau_credit,
                   side_impulse_bws=side_load*dt/weight, loaded_slip_m=np.where(loads >= threshold, speeds, 0.).sum(axis=1)*dt,
                   over_bodyweight_s=np.maximum(0., force[:, 1:lower+1].sum(axis=1)/weight-1.).sum(axis=1)*dt,
                   clip_s=np.clip(clipping[ids], 0., 1.).mean(axis=1)*dt, joint_risk_s=joint_risk.max(axis=1)*dt,
                   support_ankle_risk_s=ankle.max(axis=1)*dt, time_s=np.full(n, dt))
        weighted = {key: np.bincount(ids, weights=values, minlength=last+1) * cfg["weights"][key] for key, values in raw.items()}
    source = result["outcome"]
    complete = source == "landing_stabilized" and crossing is not None and len(down) == k
    outcome = "complete" if complete else "incomplete" if source == "landing_stabilized" else source
    for key, value in terminal_credits(outcome, n*dt, cfg).items():
        weighted.setdefault(key, np.zeros(last+1))[-1] += value
    reward = sum(weighted.values())
    if not complete:
        assert reward.sum() <= .25 + 2*SUPPORT_PER_FLIGHT + PLATFORM_CROSSING - 3. - .02*HORIZON + 1e-9
    row = dict(run_id=folder.name, rise_m=course["riser_height_m"], going_m=course["going_m"],
               observed=source, reward_outcome=outcome, stable_up=len(up), qualified_crossing=int(crossing is not None),
               credited_down=len(down) if crossing is not None else 0, accepted=n, actions=last+1,
               return_gamma1=reward.sum(), return_gamma0995=np.dot(.995**np.arange(last+1), reward),
               **{f"total_{key}":v.sum() for key,v in weighted.items()})
    return row, times, weighted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = load(DIRECTIONAL / "config.json")
    config.update(horizon_s=HORIZON)
    config["weights"].update(support=1., platform=1.)
    mass = load(MODEL)["model_total_mass_kg"]
    folders = sorted(r.parent for r in args.episodes.glob("*/result.json"))
    if not folders:
        raise ValueError("no archived episodes")
    with ExitStack() as stack:
        f = stack.enter_context((args.output / "trials.csv").open("x", newline=""))
        a = csv.writer(open_gzip_text(args.output / "actions.csv.gz", stack), lineterminator="\n")
        terms = list(config["weights"])
        a.writerow(["run_id", "action_id", "time_s", *terms, "action_reward"])
        for i, folder in enumerate(folders):
            row, times, weighted = score_episode(folder, config, mass)
            if i == 0:
                w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
            for j, t in enumerate(times):
                values = [weighted[key][j] for key in terms]
                a.writerow([folder.name, j, f"{t:.3f}", *[f"{v:.12g}" for v in values], f"{sum(values):.12g}"])
    files = ["trials.csv", "actions.csv.gz"]
    record = {f: dict(bytes=(args.output/f).stat().st_size, sha256=hashlib.sha256((args.output/f).read_bytes()).hexdigest()) for f in files}
    (args.output / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
