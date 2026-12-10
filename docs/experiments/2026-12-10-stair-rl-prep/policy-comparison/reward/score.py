# Author: Codex (IIC)
"""Replay a proposed finite-horizon directional reward on fixed public-policy traces."""
import argparse
import csv
import gzip
import io
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "reward"))
from replay import MODEL, load, supported_levels

SIDES = ("left", "right")


def spans(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def approach_credit(contact, load, xyz, t0, start_x, fraction, swing_ticks, swing_dx):
    """Credit approach advances upon touchdown of an actual forward-moving swing."""
    changes = np.zeros(len(xyz))
    x = xyz[:, 1:, 0]
    origin = x[max(t0-1, 0)]
    for side in range(2):
        for start, end in spans(~contact[:, side]):
            if start < max(t0, 1) or end == len(x) or end-start < swing_ticks:
                continue
            if not np.all(load[start:start+swing_ticks, 1-side] >= fraction) or load[end, side] <= 0:
                continue
            if x[end-1, side] - x[start-1, side] < swing_dx:
                continue
            progress = (x[end-1, side] - origin[side]) / (start_x-origin[side])
            changes[end] = max(changes[end], np.clip(progress, 0., 1.))
    return np.diff(np.maximum.accumulate(changes), prepend=0.)


def ordered(force, tangential_speed, weight, cfg):
    duration = round(cfg["support_contiguous_s"] / cfg["physics_dt_s"])
    clamp = cfg["support_max_tangential_speed_m_s"]
    qualifying = np.where(tangential_speed <= clamp, force, 0.)
    args = weight, cfg["support_min_bodyweight_fraction"], duration
    return supported_levels(force, *args), supported_levels(qualifying, *args)


def classify(source, outside, hold, levels, count):
    if outside:
        return "course_exit"
    if source in ("hardware_limit_exceeded", "fall"):
        return source
    if hold and levels == count:
        return "complete"
    if source == "time_limit":
        return "deadline"
    if source in ("landing_stabilized", "incomplete_descent"):
        return "incomplete"
    raise ValueError(f"Unexpected recorded outcome {source}")


def terminal_credits(outcome, elapsed, cfg):
    weights = cfg["weights"]
    finished = outcome == "complete"
    return {"finish": weights["finish"]*finished,
            "unfinished": weights["unfinished"]*(not finished),
            "hazard": weights["hazard"]*(outcome in ("hardware_limit_exceeded", "course_exit", "fall")),
            "time_s": 0. if finished else weights["time_s"]*max(0., cfg["horizon_s"]-elapsed)}


def read_contacts(p, n, course):
    count = course["step_count"]
    names = list(p["geom_names"])
    # Surface order is approach, 1..K treads, dedicated destination, outside floor (down).
    descent = course["terrain"] == "stairs_down"
    surfaces = (["iic_upper_approach" if descent else "iic_floor"]
                + [f"iic_tread_{k+1}" for k in range(count)] + ["iic_landing"])
    if descent:
        surfaces.append("iic_floor")
    lookup = np.full(len(names), -1)
    lookup[[names.index(name) for name in surfaces]] = np.arange(len(surfaces))
    steps, foot, geom = (p[k] for k in ("contact_step", "contact_foot", "contact_terrain_geom"))
    f = p["contact_wrench_local"][:, 0]
    valid = (steps < n) & (foot >= 0) & (geom >= 0) & (lookup[geom] >= 0) & (f > 0) & (p["contact_dist_m"] <= 0)
    top = valid & p["contact_top"]
    dst = (steps[top], lookup[geom[top]], foot[top])
    force = np.zeros((n, len(surfaces), 2))
    friction_speed_num = np.zeros_like(force)
    np.add.at(force, dst, f[top])
    np.add.at(friction_speed_num, dst, f[top] * p["contact_slip_speed_m_s"][top])
    side = valid & ~p["contact_top"] & np.isin(lookup[geom], np.arange(1, count+1))
    side_force = np.bincount(steps[side], weights=f[side], minlength=n)
    floor = top & (geom == names.index("iic_floor"))
    if not descent:
        x, y = p["contact_pos_m"][:, :2].T
        floor &= (x > course["landing_end_x_m"]) | ((x >= course["start_x_m"]) & (abs(y) > course["width_m"]/2))
    exits = np.flatnonzero(floor)
    return force, friction_speed_num, side_force, int(steps[exits].min()) if exits.size else None


def score(folder, cfg, mass):
    m, result = (load(folder / f) for f in ("manifest.json", "result.json"))
    assert m["run_id"] == folder.name and m["status"] == "COMPLETE"
    course, source_outcome = result["course"], result["outcome"]
    assert course["terrain"] in ("stairs", "stairs_down") and m["landing_hold_s"] == cfg["hold_s"]
    dt, period = cfg["physics_dt_s"], cfg["policy_dt_s"]
    assert (m["physics_dt_s"], m["policy_dt_s"]) == (dt, period)
    assert np.isclose(m["duration_limit_s"], cfg["horizon_s"])
    weight = mass * np.linalg.norm(m["gravity_m_s2"])
    threshold = weight * cfg["support_min_bodyweight_fraction"]
    count = course["step_count"]
    with np.load(folder / "physics_steps.npz") as p, np.load(folder / "commands.npz") as c:
        ok = p["accepted"]
        n_original = int(ok.sum())
        assert n_original == m["accepted_steps"]
        np.testing.assert_array_equal(ok, np.arange(len(ok)) < n_original)
        np.testing.assert_array_equal(c["joint_names"], p["joint_names"])
        np.testing.assert_array_equal(c["inference_id"], np.arange(len(c["inference_id"])))
        force, speed_num, side_force, outside = read_contacts(p, n_original, course)
        n = n_original if outside is None else outside+1
        # An old, longer episode can contain action updates after the proposed first exit.
        # A rejected candidate can belong to a new action with zero accepted substeps.
        terminal_id = int(p["inference_id"][-1 if outside is None else outside])
        ids = p["inference_id"][:n]
        last_s = float(p["time_post_s"][n-1])
        phase = c["velocity_command"][:, 0]
        moving = np.flatnonzero(phase[ids] > 0)
        first_walk = moving[0] if moving.size else n
        times = c["time_s"][:terminal_id+1]
        xyz = p["body_xyz_m"][:n]
        contact = p["foot_contact"][:n]
        force, speed_num = force[:n], speed_num[:n]
        all_force = force.sum(axis=1)
        shape_force = force[:, 1:count+1].copy()
        shape_speed_num = speed_num[:, 1:count+1].copy()
        shape_force[:, -1] += force[:, count+1]
        shape_speed_num[:, -1] += speed_num[:, count+1]
        level_speed = np.divide(shape_speed_num, shape_force, out=np.zeros_like(shape_force), where=shape_force > 0)
        nominal, milestones = ordered(shape_force, level_speed, weight, cfg)
        np.testing.assert_array_equal(ordered(shape_force[:, :, ::-1], level_speed[:, :, ::-1], weight, cfg)[1], milestones)
        all_speed = np.divide(speed_num.sum(axis=1), all_force, out=np.zeros_like(all_force), where=all_force > 0)
        approach = np.zeros(n)
        if moving.size:
            approach = approach_credit(contact, all_force, xyz, first_walk, course["start_x_m"], threshold,
                                       round(cfg["swing_min_s"]/dt), cfg["swing_min_forward_m"])
        name = list(c["joint_names"])
        span = c["upper_rad"] - c["lower_rad"]
        vmax = c["max_dq_rad_s"]
        risk_q = 1-p["position_margin_rad"][:n] / (cfg["angle_margin_span_fraction"] * span)
        risk_dq = 1-p["velocity_margin_rad_s"][:n] / (cfg["speed_margin_fraction"] * vmax)
        risk = np.clip(np.maximum(risk_q, risk_dq), 0., 1.)
        relevant = force[:, 0] if course["terrain"] == "stairs_down" else shape_force[:, 0]
        ankle_risk = np.zeros((n, 2))
        for side, label in enumerate(SIDES):
            axes = [name.index(f"{label}_ankle_{d}_joint") for d in ("pitch", "roll")]
            ankle_risk[:, side] = np.where(relevant[:,side] >= threshold, risk[:, axes].max(axis=1), 0.)
        clip = abs(c["mapped_target_rad"] - c["applied_target_rad"]) / (vmax * period)
        support = np.zeros(n)
        support[milestones] = 1/count
        terms = dict(approach=approach, support=support,
                     side_impulse_bws=side_force[:n]*dt/weight,
                     loaded_slip_m=np.where(all_force >= threshold, all_speed, 0.).sum(axis=1)*dt,
                     over_bodyweight_s=np.maximum(0., shape_force.sum(axis=1)/weight - 1.).sum(axis=1)*dt,
                     clip_s=np.clip(clip[ids], 0., 1.).mean(axis=1)*dt, joint_risk_s=risk.max(axis=1)*dt,
                     support_ankle_risk_s=ankle_risk.max(axis=1)*dt, time_s=np.full(n, dt))
        # Require a clean, stationary finish in the goal area at 50 Hz AND actual positive
        # bilateral load on the destination for every 2 ms interval in this 1 s.
        hold_ticks = round(cfg["hold_s"]/dt)
        cycle = round(period/dt)
        idx = np.arange(n-hold_ticks+cycle-1, n, cycle)
        hold = False
        if n >= hold_ticks and len(idx) and (n % cycle == 0):
            sl = slice(n-hold_ticks, n)
            pos = xyz[idx, 0]
            q = p["body_quat_wxyz"][idx, 0]
            speed = np.linalg.norm(p["body_twist_world"][idx, 0, 3:5], axis=1)
            inside = ((pos[:, 0] >= course["finish_x_m"]) & (pos[:, 0] <= course["landing_end_x_m"])
                      & (abs(pos[:, 1]) < course["width_m"]/2) & (pos[:, 2] > course["landing_z_m"]+.5)
                      & (1 - 2*(q[:,1]**2 + q[:,2]**2) > .8))
            hold = bool(inside.all() and (speed <= cfg["max_stopped_horizontal_speed_m_s"]).all()
                        and (c["velocity_command"][ids[sl]] == 0).all() and (force[sl, count+1] > 0).all())

    outcome = classify(source_outcome, outside is not None, hold, len(milestones), count)
    weighted = {key: np.bincount(ids, weights=values, minlength=terminal_id+1) * cfg["weights"][key]
                for key, values in terms.items()}
    for key, value in terminal_credits(outcome, n*dt, cfg).items():
        if key not in weighted:
            weighted[key] = np.zeros(terminal_id+1)
        weighted[key][-1] += value
    r = sum(weighted.values())
    indices = np.arange(len(r))
    reduced = dict(run_id=folder.name, direction=course["terrain"], height_mm=round(abs(course["riser_height_m"])*1000),
                   recorded=source_outcome, scored=outcome, nominal_levels=len(nominal), stable_levels=len(milestones),
                   hold_verified=int(hold), recorded_s=result["sim_time_s"], scored_last_accepted_s=round(last_s, 6),
                   terminal_action=terminal_id, discounted_sensitivity=float(np.dot(cfg["sensitivity_gamma"]**indices, r)),
                   total_return=float(r.sum()), **{f"sum_{k}": float(v.sum()) for k, v in weighted.items()})
    return reduced, times, weighted


def open_gzip_text(path, stack):
    raw = stack.enter_context(path.open("xb"))
    gz = stack.enter_context(gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0))
    return stack.enter_context(io.TextIOWrapper(gz, encoding="utf-8", newline=""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("groups", nargs="+", type=Path, help="directories with one subfolder per complete trial")
    args = parser.parse_args()
    cfg = load(HERE/"config.json")
    mass = load(MODEL)["model_total_mass_kg"]
    folders = [r.parent for group in args.groups for r in sorted(group.glob("*/result.json"))]
    if not folders or len({p.name for p in folders}) != len(folders):
        raise ValueError("No episodes or duplicate run IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        f = stack.enter_context((args.output/"trials.csv").open("x", newline=""))
        a = csv.writer(open_gzip_text(args.output/"actions.csv.gz", stack), lineterminator="\n")
        a.writerow(["run_id","action_id","policy_s",*cfg["weights"],"action_reward"])
        for i, folder in enumerate(folders):
            row, times, terms = score(folder, cfg, mass)
            if i == 0:
                w = csv.DictWriter(f, fieldnames=row.keys(), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
            for j, t in enumerate(times):
                values = [terms[k][j] for k in cfg["weights"]]
                a.writerow([folder.name, j, f"{t:.3f}", *(f"{v:.9g}" for v in values), f"{sum(values):.9g}"])


if __name__ == "__main__":
    main()
