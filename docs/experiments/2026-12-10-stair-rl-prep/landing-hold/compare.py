# Author: Codex (IIC)
"""Check paired trajectory prefixes and count commanded holds in guarded MuJoCo."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


STATIC = {"geom_names", "body_names", "joint_names", "signs", "q_default_policy_rad",
          "action_scale", "kp", "kd", "lower_rad", "upper_rad", "max_dq_rad_s", "max_torque_nm"}


def check_prefix(prior, current, require_complete):
    checked = 0
    for stem in ("depth_frames", "policy_steps", "commands", "physics_steps"):
        with np.load(prior / f"{stem}.npz") as before, np.load(current / f"{stem}.npz") as after:
            assert set(before.files) == set(after.files)
            for key in before.files:
                if key in ("run_id", "episode_id"):
                    assert before[key].item() == prior.name and after[key].item() == current.name
                    continue
                old = before[key]
                new = after[key]
                if key not in STATIC and not require_complete:
                    new = new[:len(old)]
                np.testing.assert_array_equal(old, new, err_msg=f"{prior.name} {stem}.{key}")
                checked += 1
            if stem == "physics_steps":
                steps = len(before["accepted"])
                contacts = len(before["contact_step"])
    old_csv = (prior / "trajectory.csv").read_bytes()
    new_csv = (current / "trajectory.csv").read_bytes()
    assert new_csv.startswith(old_csv) and (not require_complete or new_csv == old_csv)
    return checked, steps, contacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="directory for new CSVs")
    args = parser.parse_args()
    stage = args.runs / "landing-hold-1210/hold"
    records = read(stage / "stage-results.json")["records"]
    assert len(records) == len({record["run_id"] for record in records}) == 30
    trials = []
    for record in records:
        assert record["status"] == "VALID"
        current = stage / record["run_id"]
        seed = record["seed"]
        mm = round(record["height"] * 1000)
        if mm == 50:
            prior = args.runs / f"matrix-1209/M1/M1-h050-s{seed}"
        else:
            prior = args.runs / f"height-prep-1210/height/height-h{mm:03d}-s{seed}"
        old, new = (read(path / "result.json") for path in (prior, current))
        old_meta, new_meta = (read(path / "manifest.json") for path in (prior, current))
        for key in ("seed", "initial_y_m", "initial_qpos", "initial_qvel", "model_sha256",
                    "xml_sha256", "urdf_sha256", "physics_dt_s", "policy_dt_s", "duration_limit_s"):
            assert old_meta[key] == new_meta[key]
        arrived = old["outcome"] == "landing_reached"
        assert arrived == (new["landing_first_reached_s"] is not None)
        if arrived:
            assert abs(new["landing_first_reached_s"] - old["sim_time_s"]) < 1e-8
        else:
            assert old["outcome"] == new["outcome"] and old["sim_time_s"] == new["sim_time_s"]
        fields, steps, contacts = check_prefix(prior, current, not arrived)
        limits = new["hardware_limits"]
        kinds = tuple(key for key in ("position_rad", "velocity_rad_s", "actuator_torque_nm")
                      if limits[key]["joint"] is not None)
        trials.append(dict(run_id=current.name, original_run_id=prior.name, height_m=record["height"],
                           seed=seed, initial_y_m=record["y"], status=record["status"],
                           original_outcome=old["outcome"], original_end_s=old["sim_time_s"],
                           arrived=int(arrived), first_arrival_s=new["landing_first_reached_s"],
                           outcome=new["outcome"], last_accepted_s=limits["last_accepted_sim_time_s"],
                           continuous_stop_at_end_s=new["continuous_stopped_s"],
                           rejected_s=limits["rejected_substep_time_s"],
                           violated_quantity=" ".join(kinds),
                           violated_joint=" ".join(limits[key]["joint"] for key in kinds),
                           identical_npz_fields=fields, identical_physics_candidate_prefix=steps,
                           identical_contact_point_prefix=contacts, identical_trajectory_csv_prefix=True))
    conditions = []
    for height in sorted({trial["height_m"] for trial in trials}):
        group = [trial for trial in trials if trial["height_m"] == height]
        counts = Counter(trial["outcome"] for trial in group)
        reached = sum(trial["arrived"] for trial in group)
        stopped = counts["landing_stabilized"]
        conditions.append(dict(height_m=height, trials=len(group), valid=len(group), invalid=0,
                               reached=reached, held_1s=stopped, failed=len(group)-stopped,
                               pre_arrival_guard=sum(t["outcome"] == "hardware_limit_exceeded" and not t["arrived"] for t in group),
                               post_arrival_guard=sum(t["outcome"] == "hardware_limit_exceeded" and t["arrived"] for t in group),
                               post_arrival_timeout=sum(t["outcome"] == "time_limit" and t["arrived"] for t in group),
                               fall=counts["fall"]))
    write_csv(args.output / "trials.csv", trials)
    write_csv(args.output / "conditions.csv", conditions)


if __name__ == "__main__":
    main()
