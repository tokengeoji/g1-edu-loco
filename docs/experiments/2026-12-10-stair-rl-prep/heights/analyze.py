# Author: Codex (IIC)
"""Join historical endpoints and new matched seeds using actually loaded, accepted contacts."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def first_contact(mask, step, times, feet):
    if not mask.any():
        return None, ""
    first_step = int(step[mask].min())
    sides = sorted(set(feet[mask & (step == first_step)]))
    return float(times[first_step]), "+".join(("left", "right")[side] for side in sides)


def extract(folder, record, reference, joint_events):
    meta, end = (load(folder / name) for name in ("manifest.json", "result.json"))
    mm = round(1000 * record["height"])
    assert meta["run_id"] == folder.name == record["run_id"]
    assert record["status"] == "VALID" and meta["status"] == end["trace_status"] == "COMPLETE"
    assert end["outcome"] == record["outcome"]
    match_keys = ("initial_qpos", "initial_qvel", "seed", "initial_y_m", "initial_knee_offset_rad",
                  "depth_delay_ticks", "landing_hold_s", "forward_m_s", "command_start_s", "physics_dt_s",
                  "policy_dt_s", "duration_limit_s", "body_scales", "gravity_m_s2", "integrator", "solver",
                  "iterations", "camera", "model_sha256", "xml_sha256", "urdf_sha256", "providers")
    for key in match_keys:
        assert meta[key] == reference[key], (folder, key)
    assert meta["initial_y_m"] == record["y"] and meta["source_commit"] == record["source_commit"]
    course = load(folder / "terrain.json")["design"]
    assert (course["step_count"], course["going_m"], course["width_m"], course["start_x_m"],
            course["riser_height_m"]) == (4, .35, 1.3, .85, record["height"])
    rejected = load(folder / "rejected_step.json") if (folder / "rejected_step.json").exists() else {}
    violations = rejected.get("violations", [])
    with np.load(folder / "physics_steps.npz", allow_pickle=False) as phys:
        accepted, steps = phys["accepted"], phys["contact_step"]
        names, geom, feet = phys["geom_names"], phys["contact_terrain_geom"], phys["contact_foot"]
        t = phys["time_pre_s"]
        tread = np.char.startswith(names, "iic_tread_")
        loaded = (tread[np.maximum(geom, 0)] & (geom >= 0) & (feet >= 0) & accepted[steps]
                  & (phys["contact_dist_m"] <= 0) & (phys["contact_wrench_local"][:,0] > 0))
        top, side = loaded & phys["contact_top"], loaded & ~phys["contact_top"]
        first_top, first_top_foot = first_contact(top, steps, t, feet)
        first_side, first_side_foot = first_contact(side, steps, t, feet)
        levels = sorted(int(name.rsplit("_", 1)[1]) for name in names[np.unique(geom[top])])
        last_accepted = int(np.flatnonzero(accepted)[-1])
        np.testing.assert_allclose(phys["time_post_s"][last_accepted], end["sim_time_s"], rtol=0, atol=1e-9)
        assert np.all(accepted[:-1]) and bool(accepted[-1]) == (end["outcome"] == "landing_reached")
        candidate_count, rejected_count = len(accepted), int((~accepted).sum())
        contact_count = len(steps)
        assert bool(violations) == bool(rejected_count)
        if rejected_count:
            i = rejected["inference_id"]
            with np.load(folder / "commands.npz", allow_pickle=False) as cmd:
                for v in violations:
                    j = v["index"]
                    assert cmd["joint_names"][j] == phys["joint_names"][j] == v["joint"]
                    joint_events.append(dict(run_id=folder.name, height_mm=mm, seed=record["seed"],
                                             inference_id=i, physics_step=rejected["physics_step"],
                                             rejected_sim_s=rejected["candidate_sim_s"], field=v["field"], joint=v["joint"],
                                             value=v["value"], lower=v["lower"], upper=v["upper"], excess=v["excess"],
                                             raw_mapped_target_rad=cmd["mapped_target_rad"][i,j],
                                             target_rad=cmd["applied_target_rad"][i,j],
                                             position_clipped=bool(cmd["position_clip_mask"][i,j]),
                                             rate_clipped=bool(cmd["rate_clip_mask"][i,j]),
                                             q_pre_rad=phys["q_pre_rad"][-1,j], dq_pre_rad_s=phys["dq_pre_rad_s"][-1,j],
                                             q_post_rad=phys["q_post_rad"][-1,j], dq_post_rad_s=phys["dq_post_rad_s"][-1,j],
                                             requested_nm=phys["torque_requested_nm"][-1,j],
                                             applied_nm=phys["torque_applied_nm"][-1,j]))
    return dict(height_mm=mm, seed=record["seed"], initial_y_m=meta["initial_y_m"], run_id=folder.name,
                source=record["stage"], plan_id=record["plan_id"], full_trace="COMPLETE",
                outcome=end["outcome"], landing=int(end["hardware_qualified_landing"]),
                first_loaded_riser_s=first_side, first_riser_foot=first_side_foot,
                first_loaded_tread_s=first_top, first_tread_foot=first_top_foot,
                highest_loaded_tread=max(levels, default=0), last_accepted_s=end["sim_time_s"],
                max_progress_x_m=end["max_progress_x_m"], frames=meta["frames"], inferences=meta["inferences"],
                physics_candidates=candidate_count, rejected_candidates=rejected_count, contact_points=contact_count,
                failed_fields="|".join(v["field"] for v in violations), failed_joints="|".join(v["joint"] for v in violations),
                raw_location=f"{folder.parent.name}/{folder.name}")


def wilson(n, total):
    z = 1.959963984540054
    p = n / total
    centre = p + z*z/(2*total)
    radius = z * math.sqrt((p*(1-p) + z*z/(4*total)) / total)
    scale = 1 + z*z/total
    return max(0., (centre-radius)/scale), min(1., (centre+radius)/scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("endpoint_m1", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stage = load(args.raw / "height/stage-results.json")
    plan_file = Path(__file__).with_name("plan.json")
    plan = load(plan_file)
    assert stage["plan_id"] == hashlib.sha256(plan_file.read_bytes()).hexdigest()
    records = {r["run_id"]:r for r in stage["records"]}
    expected = {r["run_id"]:r for r in plan["trials"] if r["stage"] == "height"}
    assert set(records) == set(expected)
    assert datetime.fromisoformat(plan["preregistered_utc"]) < min(
        datetime.fromisoformat(load(p)["opened_utc"]) for p in args.raw.glob("*/*/manifest.json"))
    rows, joint_events = [], []
    for mm in (50, 55, 60, 65, 70, 75):
        for seed in range(1000, 1010):
            ref = load(args.endpoint_m1 / f"M1-h050-s{seed}" / "manifest.json")
            if mm in (50, 75):
                folder = args.endpoint_m1 / f"M1-h{mm:03d}-s{seed}"
                record = load(args.endpoint_m1 / "_records" / (folder.name + ".json"))
                assert record["plan_id"] == plan["endpoint_matrix_id"]
            else:
                folder = args.raw / "height" / f"height-h{mm:03d}-s{seed}"
                record = records[folder.name]
                assert expected[folder.name] == {k:record[k] for k in expected[folder.name]}
            rows.append(extract(folder, record, ref, joint_events))
    write_csv(args.out / "trials.csv", rows)
    write_csv(args.out / "violations.csv", joint_events)
    conditions, pairs = [], []
    groups = {h:[r for r in rows if r["height_mm"] == h] for h in sorted({r["height_mm"] for r in rows})}
    for h, group in groups.items():
        n = len(group)
        top = sum(r["first_loaded_tread_s"] is not None for r in group)
        wins = sum(r["landing"] for r in group)
        low, high = wilson(wins, n)
        assert all((not r["landing"]) or (r["first_loaded_tread_s"] is not None) for r in group)
        conditions.append(dict(height_mm=h, source=group[0]["source"], total=n, success=wins,
                               guard_failure=n-wins, invalid=0, reached_riser=sum(r["first_riser_foot"]!="" for r in group),
                               loaded_any_tread=top, failed_before_any_tread=n-top, failed_after_tread=top-wins,
                               supported_last_tread=sum(r["highest_loaded_tread"]==4 for r in group),
                               wilson95_low=round(low,5), wilson95_high=round(high,5)))
    heights = list(groups)
    for a,b in zip(heights, heights[1:]):
        for left, right in zip(groups[a], groups[b]):
            assert left["seed"] == right["seed"] and left["initial_y_m"] == right["initial_y_m"]
            pairs.append(dict(lower_mm=a, upper_mm=b, seed=left["seed"], lower_id=left["run_id"], upper_id=right["run_id"],
                              lower_landed=left["landing"], upper_landed=right["landing"],
                              lower_tread=int(left["first_loaded_tread_s"] is not None),
                              upper_tread=int(right["first_loaded_tread_s"] is not None)))
    write_csv(args.out / "conditions.csv", conditions)
    write_csv(args.out / "paired.csv", pairs)


if __name__ == "__main__":
    main()
