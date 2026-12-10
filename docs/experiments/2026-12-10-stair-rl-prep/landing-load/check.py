#!/usr/bin/env python3
# Author: Codex (IIC)
"""Audit the last accepted second after the landing stop command, at 500 Hz."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def longest_gap_ms(both_loaded, dt):
    # True padding closes runs at either end, including an entirely unloaded window.
    boundaries = np.diff(np.r_[True, both_loaded, True].astype(int))
    starts = np.flatnonzero(boundaries == -1)
    ends = np.flatnonzero(boundaries == 1)
    return round(float(np.max(ends - starts, initial=0)) * dt * 1000, 6)


def audit(path):
    result = json.loads((path / "result.json").read_text())
    meta = json.loads((path / "manifest.json").read_text())
    dt = meta["physics_dt_s"]
    if (meta["run_id"] != path.name or meta["status"] != "COMPLETE"
            or dt != .002 or meta["policy_dt_s"] != .02 or meta["landing_hold_s"] != 1.):
        raise ValueError(f"{path}: expected complete 500 Hz/50 Hz, 1 s hold trace")
    arrival = result["landing_first_reached_s"]
    row = dict(episode_id=path.name, rise_m=result["course"]["riser_height_m"],
               seed=meta["seed"], outcome_50hz=result["outcome"],
               arrival_s=None if arrival is None else round(arrival, 6),
               last_accepted_s=result["sim_time_s"], window_start_s=None,
               postarrival_window_steps=0, dual_loaded_steps=None, dual_loaded_ms=None,
               longest_dual_load_gap_ms=None, max_torso_xy_speed_m_s=None,
               over_0p10_m_s_steps=None, dual_floor_loaded_steps=None,
               final_torso_x_m=None, landing_end_x_m=result["course"]["landing_end_x_m"],
               first_far_floor_load_pre_s=None,
               trailing_dual_load_and_speed_ok_ms=None,
               full_second_dual_load_and_speed_ok=None)

    with np.load(path / "physics_steps.npz") as phys, np.load(path / "commands.npz") as cmd:
        if phys["episode_id"].item() != path.name or cmd["run_id"].item() != path.name:
            raise ValueError(f"{path}: mismatched trace IDs")
        pre, post, ok = phys["time_pre_s"], phys["time_post_s"], phys["accepted"]
        accepted = np.flatnonzero(ok)
        if (not np.array_equal(accepted, np.arange(meta["accepted_steps"]))
                or len(ok) != meta["candidate_steps"]
                or not np.allclose(post - pre, dt, atol=1e-9, rtol=0)
                or not np.allclose(pre[1:], post[:-1], atol=1e-9, rtol=0)):
            raise ValueError(f"{path}: inconsistent physics timeline")
        end = float(post[accepted[-1]]) if accepted.size else 0.
        if not np.isclose(end, result["sim_time_s"], atol=1e-9, rtol=0):
            raise ValueError(f"{path}: last accepted time differs from result")
        torso, = np.flatnonzero(phys["body_names"] == "torso_link")
        if accepted.size:
            row["final_torso_x_m"] = round(float(phys["body_xyz_m"][accepted[-1], torso, 0]), 6)
        if arrival is None:
            return row
        steps = np.flatnonzero(ok & (pre >= max(arrival, end - 1.) - 1e-9))
        if steps.size == 0:
            return row
        ids = phys["inference_id"][steps]
        cmd_ids = cmd["inference_id"]
        if (not np.array_equal(cmd_ids, np.arange(len(cmd_ids)))
                or not np.all(cmd["velocity_command"][ids] == 0)):
            raise ValueError(f"{path}: expected zero velocity command across audit window")
        landing, = np.flatnonzero(phys["geom_names"] == "iic_landing")
        floor, = np.flatnonzero(phys["geom_names"] == "iic_floor")
        # Forces are solver samples at pre. Twist is recomputed at the accepted post state.
        foot = phys["contact_foot"]
        parents = phys["contact_step"]
        loaded = phys["contact_top"] & (phys["contact_dist_m"] <= 0) & (phys["contact_wrench_local"][:, 0] > 0)
        geom = phys["contact_terrain_geom"]
        far_floor = (loaded & (geom == floor) & (foot >= 0) & ok[parents]
                     & (pre[parents] >= arrival - 1e-9)
                     & (phys["contact_pos_m"][:, 0] > row["landing_end_x_m"]))
        if far_floor.any():
            first_step = parents[far_floor].min()
            row["first_far_floor_load_pre_s"] = round(float(pre[first_step]), 6)

        def bilateral(surface):
            contacts = loaded & (geom == surface)
            return (np.isin(steps, parents[contacts & (foot == 0)])
                    & np.isin(steps, parents[contacts & (foot == 1)]))
        both = bilateral(landing)
        speed = np.linalg.norm(phys["body_twist_world"][steps, torso, 3:5], axis=1)
        if not np.isfinite(speed).all():
            raise ValueError(f"{path}: nonfinite torso speed")
        bad_steps = np.flatnonzero(~both | (speed > .10))
        trailing_steps = len(steps) if not bad_steps.size else len(steps) - 1 - int(bad_steps[-1])
        row.update(window_start_s=round(float(pre[steps[0]]), 6),
                   postarrival_window_steps=len(steps), dual_loaded_steps=int(both.sum()),
                   dual_loaded_ms=round(float(both.sum()) * dt * 1000, 6),
                   longest_dual_load_gap_ms=longest_gap_ms(both, dt),
                   max_torso_xy_speed_m_s=round(float(speed.max()), 9),
                   over_0p10_m_s_steps=int(np.sum(speed > .10)),
                   dual_floor_loaded_steps=int(bilateral(floor).sum()),
                   trailing_dual_load_and_speed_ok_ms=round(trailing_steps * dt * 1000, 6),
                   full_second_dual_load_and_speed_ok=bool(
                       len(steps) == 500 and both.all() and speed.max() <= .10))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="+", type=Path, help="complete hold episode directories")
    rows = [audit(p) for p in parser.parse_args().episodes]
    if len({row["episode_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate episode ID")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
