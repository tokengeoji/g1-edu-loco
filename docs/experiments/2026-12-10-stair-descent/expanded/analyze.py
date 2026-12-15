# Author: Codex (IIC)
"""Summarize each matched cell and extract physical, contact and action evidence."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
EXPERIMENTS = STUDY.parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


physics = module("descent_physics", STUDY / "physics/analyze.py")
lead = module("first_foot", EXPERIMENTS / "2026-12-10-stair-rl-prep/lead-foot/analyze.py")
model = physics.load(EXPERIMENTS / "2026-12-09-hiking-reproduction/hardware-model.json")
META_SAME = ("python", "machine", "mujoco", "onnxruntime", "numpy", "providers", "model_sha256",
             "xml_sha256", "urdf_sha256", "code_sha256", "seed", "initial_y_m", "initial_qvel",
             "initial_knee_offset_rad", "duration_limit_s", "command_start_s", "physics_dt_s",
             "policy_dt_s", "integrator", "solver", "iterations", "gravity_m_s2", "camera",
             "body_scales", "depth_delay_ticks", "landing_hold_s")
FOOT_EVENTS = ("lift_20ms", "forward_50mm", "edge_cross", "tread_touch", "tread_support")
OUTCOMES = ("landing_stabilized", "hardware_limit_exceeded", "course_exit", "incomplete_descent",
            "fall", "time_limit")


def analyze(task):
    record, root, controls = task
    folder = root / record["run_id"]
    control = controls / record["reference"]
    assert record["status"] == "VALID"
    source, ref = (physics.load(p / "manifest.json") for p in (folder, control))
    for key in META_SAME:
        assert source[key] == ref[key], (folder.name, key)
    course, ref_course = (physics.load(p / "result.json")["course"] for p in (folder, control))
    for key in ("riser_height_m", "width_m", "ground_z_m", "landing_z_m", "terrain"):
        assert course[key] == ref_course[key], key
    condition = dict(step_count=record["steps"], going_m=record["going"], start_x_m=record["approach"],
                     forward_m_s=record["speed"])
    used = dict(course, forward_m_s=source["forward_m_s"])
    base = dict(ref_course, forward_m_s=ref["forward_m_s"])
    assert all(used[k] == v for k,v in condition.items())
    assert sum(used[k] != base[k] for k in condition) == 1
    q = np.asarray(source["initial_qpos"]) - ref["initial_qpos"]
    q[2] -= course["upper_z_m"] - ref_course["upper_z_m"]
    np.testing.assert_allclose(q, 0., rtol=0, atol=1e-14)
    row, contacts, violations = physics.examine(folder, model)
    side = lead.analyze(folder, "expanded-descent", model)
    for event in FOOT_EVENTS:
        row[event + "_foot"] = side[event + "_foot"]
        row[event + "_s"] = side[event + "_s"]
    assert (row["tread_support_foot"] != "none") == (row["ordered_levels"] > 0)
    row.update(reference=control.name, variant=record["run_id"].split("-")[1], **condition)
    row.update({k:source[k] for k in ("frames", "inferences", "candidate_steps")})
    return row, contacts, violations


def save(path, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("x", newline="") as out:
        w = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(rows, ref):
    groups = defaultdict(list)
    for row in rows:
        groups[row["height_mm"], row["variant"]].append(row)
    out = []
    for (height, variant), group in groups.items():
        successes = [r["ordered_stop"] for r in group]
        baseline = [int(ref[r["reference"]]["ordered_stop"]) for r in group]
        deltas = [a-b for a,b in zip(successes, baseline)]
        n = len(group)
        assert n == 10 and len({r["seed"] for r in group}) == n
        c = Counter(r["outcome"] for r in group)
        cell = dict(height_mm=height, variant=variant, n=n, valid=n, invalid=0, success=sum(successes),
                    reference_success=sum(baseline), paired_gained=deltas.count(1),
                    paired_lost=deltas.count(-1), paired_same=deltas.count(0))
        for name, values in (("success", successes), ("paired_delta", deltas)):
            drop_one = [(sum(values)-x)/(n-1) for x in values]
            cell[name + "_fraction"] = round(sum(values)/n, 4)
            cell[name + "_leave_one_seed_out_min"] = round(min(drop_one), 4)
            cell[name + "_leave_one_seed_out_max"] = round(max(drop_one), 4)
        cell["ordered_all_levels"] = sum(r["ordered_levels"] == r["step_count"] for r in group)
        cell.update({k:c[k] for k in OUTCOMES})
        assert sum(c.values()) == sum(cell[k] for k in OUTCOMES) == n
        for event in FOOT_EVENTS:
            counts = Counter(r[event + "_foot"] for r in group)
            for side in ("left", "right", "tie", "none"):
                cell[f"{event}_{side}"] = counts[side]
        for key in ("first_lower_contact_point_vz_pre_m_s", "first_lower_peak_40_ms_bw", "first_lower_impulse_40_ms_ns"):
            data = [r[key] for r in group if r[key] is not None]
            cell[key + "_n"] = len(data)
            cell[key + "_median"] = median(data) if data else None
        out.append(cell)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("expanded", type=Path)
    p.add_argument("controls", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    main = physics.load(args.expanded / "expanded/stage-results.json")
    assert main["plan_id"] == hashlib.sha256((args.expanded / "plan.json").read_bytes()).hexdigest()
    jobs = [(r,args.expanded / "expanded",args.controls / "descent") for r in main["records"]]
    assert len(jobs) == len({r["run_id"] for r in main["records"]}) == 240
    with (STUDY / "physics/trials.csv").open() as f:
        refs = {r["run_id"]:r for r in csv.DictReader(f)}
    with ProcessPoolExecutor(args.workers) as pool:
        result = list(pool.map(analyze, jobs))
    rows = [r[0] for r in result]
    conditions = summarize(rows, refs)
    for r in rows:
        ref = refs[r["reference"]]
        r["reference_outcome"] = ref["outcome"]
        r["reference_ordered_levels"] = ref["ordered_levels"]
        r["paired_success_delta"] = r["ordered_stop"] - int(ref["ordered_stop"])
    save(args.output / "conditions.csv", conditions)
    save(args.output / "trials.csv", rows)
    save(args.output / "contacts.csv", [e for _, events, _ in result for e in events])
    save(args.output / "violations.csv", [e for _, _, events in result for e in events])


if __name__ == "__main__":
    main()
