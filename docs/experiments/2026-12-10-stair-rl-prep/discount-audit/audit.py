# Author: Codex (IIC)
"""Replay the pilot reward at its actual 50 Hz credit times, without running a policy."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REWARD = HERE.parent / "reward"
sys.path.insert(0, str(REWARD))
from replay import MODEL, load, score as undiscounted_score, supported_levels  # noqa: E402


def accepted_terms(physics, command, cfg, course, weight):
    ok = physics["accepted"]
    n = int(ok.sum())
    assert np.array_equal(ok, np.arange(len(ok)) < n)
    ids = physics["inference_id"][ok]
    dt = cfg["physics_dt_s"]
    pos = physics["body_xyz_m"][ok, 0]
    quat = physics["body_quat_wxyz"][ok, 0]
    upright = (pos[:, 2] >= .4) & (1 - 2 * (quat[:, 1]**2 + quat[:, 2]**2) >= .5)
    inside = np.abs(pos[:, 1]) < course["width_m"] / 2
    distance = (pos[:, 0] - course["start_x_m"]) / (course["finish_x_m"] - course["start_x_m"])
    frontier = np.maximum.accumulate(np.clip(np.where(upright & inside, distance, 0.), 0., 1.))
    span = command["upper_rad"] - command["lower_rad"]
    vmax = command["max_dq_rad_s"]
    clip = abs(command["mapped_target_rad"] - command["applied_target_rad"]) / (vmax * cfg["policy_dt_s"])
    q_risk = 1 - physics["position_margin_rad"][ok] / (cfg["angle_margin_span_fraction"] * span)
    v_risk = 1 - physics["velocity_margin_rad_s"][ok] / (cfg["speed_margin_fraction"] * vmax)
    risk = np.clip(np.maximum(q_risk, v_risk).max(axis=1), 0., 1.)

    steps, geom, foot = (physics[k] for k in ("contact_step", "contact_terrain_geom", "contact_foot"))
    normal = physics["contact_wrench_local"][:, 0]
    loaded = (steps < n) & (foot >= 0) & (geom >= 0) & (physics["contact_dist_m"] <= 0.) & (normal > 0.)
    levels = course["step_count"]
    names = list(physics["geom_names"])
    mapping = np.full(len(names), -1)
    for level in range(levels):
        mapping[names.index(f"iic_tread_{level + 1}")] = level
    landing = names.index("iic_landing")
    mapping[landing] = levels - 1
    stairs = loaded & (mapping[geom] >= 0)
    top = physics["contact_top"]
    side = stairs & ~top & (geom != landing)
    impulse = np.bincount(steps[side], weights=normal[side], minlength=n) * dt / weight
    select = stairs & top
    force = np.zeros((n, levels, 2))
    np.add.at(force, (steps[select], mapping[geom[select]], foot[select]), normal[select])
    totals = force.sum(axis=1)
    weighted_speed = np.zeros_like(totals)
    np.add.at(weighted_speed, (steps[select], foot[select]), normal[select] * physics["contact_slip_speed_m_s"][select])
    slip = np.divide(weighted_speed, totals, out=np.zeros_like(totals), where=totals > 0)
    threshold = cfg["support_min_bodyweight_fraction"]
    slip[totals < threshold * weight] = 0.
    milestones = supported_levels(force, weight, threshold, round(cfg["support_contiguous_s"] / dt))
    support = np.zeros(n)
    support[milestones] = 1 / levels
    return dict(frontier=np.diff(frontier, prepend=0.), stair_support=support, riser_impulse_bws=impulse,
                top_slip_m=slip.sum(axis=1)*dt, clip_s=np.clip(clip, 0., 1.).mean(axis=1)[ids]*dt,
                joint_risk_s=risk*dt, time_s=np.full(n, dt)), milestones


def score(episode, reference, cfg, mass, horizon_s):
    meta, result = (load(episode / f) for f in ("manifest.json", "result.json"))
    assert meta["status"] == "COMPLETE" and meta["run_id"] == episode.name
    dt, policy_dt = meta["physics_dt_s"], meta["policy_dt_s"]
    assert (dt, policy_dt) == (cfg["physics_dt_s"], cfg["policy_dt_s"])
    gamma = cfg["ppo"]["gamma"]
    weights = cfg["weights"]
    horizon = round(horizon_s / policy_dt)
    course = result["course"]
    with np.load(episode / "commands.npz") as command, np.load(episode / "physics_steps.npz") as physics:
        assert np.array_equal(command["joint_names"], physics["joint_names"])
        assert np.array_equal(command["inference_id"], np.arange(len(command["time_s"])))
        terms, milestones = accepted_terms(physics, command, cfg, course, mass*np.linalg.norm(meta["gravity_m_s2"]))
        accepted = physics["accepted"]
        ids = physics["inference_id"][accepted]
        post = physics["time_post_s"][accepted]
        last_id = int(physics["inference_id"][-1])
        assert last_id == len(command["time_s"]) - 1 and last_id < horizon
        if result["outcome"] == "hardware_limit_exceeded":
            assert not accepted[-1]
        else:
            assert accepted[-1]
    discounts = gamma**ids
    reward_steps = np.zeros(len(ids))
    for key, values in terms.items():
        np.testing.assert_allclose(values.sum(), float(reference[key]), rtol=0., atol=1e-9)
        reward_steps += weights[key] * values
    outcome = result["outcome"]
    events = {}
    reached = result.get("landing_first_reached_s")
    if outcome == "landing_reached":
        events["landing"] = last_id
    elif reached is not None:
        idx = np.flatnonzero(np.isclose(post, reached, atol=1e-8, rtol=0.))
        assert len(idx) == 1
        events["landing"] = int(ids[idx[0]])
    if outcome == "landing_stabilized":
        events["hold"] = last_id
    if outcome in ("hardware_limit_exceeded", "fall"):
        events["guard_or_fall"] = last_id
    if outcome == "time_limit":
        events["unfinished_timeout"] = last_id
    for key in ("landing", "hold", "guard_or_fall", "unfinished_timeout"):
        assert int(key in events) == int(float(reference[key]))
    score_gamma1 = reward_steps.sum() + sum(weights[k] for k in events)
    np.testing.assert_allclose(score_gamma1, float(reference["undiscounted_sum"]), rtol=0., atol=1e-9)
    np.testing.assert_array_equal(ids[milestones], [int(i) for i in reference["milestone_inference_id"].split()])
    ret = np.dot(discounts, reward_steps) + sum(gamma**i * weights[k] for k, i in events.items())
    idle = np.sum(gamma**np.arange(horizon)) * weights["time_s"] * policy_dt + gamma**(horizon-1) * weights["unfinished_timeout"]
    stall = None
    if milestones and course["step_count"] > 1:
        stop = milestones[0] + 1
        # Substitute the non-time prefix costs and progress into the otherwise idle timeline.
        # The constant time cost is already in idle through the full 12 s.
        stall = idle + np.dot(discounts[:stop], reward_steps[:stop] - weights["time_s"]*dt)
    return dict(run_id=episode.name, stage=reference["stage"], rise_m=course["riser_height_m"],
                steps=course["step_count"], outcome=outcome, terminal_inference_id=last_id,
                landing_inference_id=events.get("landing", ""), first_stair_support_inference_id=int(ids[milestones[0]]) if milestones else "",
                undiscounted_return=score_gamma1, gamma1_abs_error=abs(score_gamma1-float(reference["undiscounted_sum"])),
                discounted_return=ret, idealized_idle_timeout=idle, first_support_then_idealized_timeout=stall,
                observed_minus_idle=ret-idle, observed_minus_first_support_stall=ret-stall if stall is not None else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("heights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--hold", nargs=2, metavar=("HOLD_ROOT", "HOLD_CSV"), type=Path,
                   help="Score additional hold-command episodes in a separate CSV.")
    args = p.parse_args()
    cfg, mass = load(REWARD / "pilot.json"), load(MODEL)["model_total_mass_kg"]
    rows = []
    for root, ref in ((args.matrix, "baseline-reward.csv"), (args.heights, "height-reward.csv")):
        with (REWARD / ref).open() as f:
            reference = {r["run_id"]: r for r in csv.DictReader(f)}
        for run_id, row in reference.items():
            episode = root / row["stage"] / run_id if ref.startswith("baseline") else root / run_id
            rows.append(score(episode, row, cfg, mass, horizon_s=12.))
    outputs = [(args.output, rows)]
    if args.hold:
        hold_root, hold_csv = args.hold
        holds = []
        for result_path in sorted(hold_root.glob("*/result.json")):
            episode = result_path.parent
            reference = undiscounted_score(episode, cfg, mass)
            holds.append(score(episode, reference, cfg, mass, horizon_s=12.))
        if not holds:
            p.error(f"No hold episodes in {hold_root}")
        outputs.append((hold_csv, holds))
    for output, cohort in outputs:
        with output.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cohort[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(cohort)
        err = max(row['gamma1_abs_error'] for row in cohort)
        print(f"{output}: {len(cohort)} runs, max undiscounted parity error {err:.3g}")


if __name__ == "__main__":
    main()
