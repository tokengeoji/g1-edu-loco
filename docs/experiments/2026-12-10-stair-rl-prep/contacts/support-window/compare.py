# Author: Codex (IIC)
"""Compare three prospective first-tread support criteria using the same guarded SIM contact samples."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PREP = HERE.parents[1]
MODEL = PREP.parent / "2026-12-09-hiking-reproduction/hardware-model.json"


def first_hit(eligible, contact, window):
    step, foot = np.nonzero(eligible)
    if not len(step):
        return None, None, 0
    i, j = step[0], foot[0]  # Earliest physics step; deterministic left-foot tie break.
    return i, int(j), int((contact[max(0, i-window+1):i+1,j] > 0).sum())


def integral_force(force, ticks, dt):
    prefix = np.vstack((np.zeros(2), np.cumsum(force, axis=0)))
    start = np.maximum(np.arange(len(force))+1-ticks, 0)
    return (prefix[1:] - prefix[start]) * dt


def compare_one(folder, source, recorded, weight_kg):
    load = lambda name: json.loads((folder/name).read_text())
    meta, result = load("manifest.json"), load("result.json")
    assert folder.name == meta["run_id"] and meta["status"] == "COMPLETE"
    dt = meta["physics_dt_s"]
    assert np.isclose(dt, .002)
    w = weight_kg * np.linalg.norm(meta["gravity_m_s2"])
    row = dict(dataset=source, run_id=folder.name, outcome=result["outcome"], levels=result["course"]["step_count"])
    with np.load(folder / "physics_steps.npz", allow_pickle=False) as p:
        good = p["accepted"]
        n = int(good.sum())
        assert np.array_equal(good, np.arange(len(good)) < n)
        t_pre, t_post = p["time_pre_s"][:n], p["time_post_s"][:n]
        np.testing.assert_allclose(t_post-t_pre, dt, atol=1e-12)
        names = list(p["geom_names"])
        ids = [names.index("iic_tread_1")]
        if row["levels"] == 1:
            ids.append(names.index("iic_landing"))
        steps, feet, geom = (p[key] for key in ("contact_step","contact_foot","contact_terrain_geom"))
        normal = p["contact_wrench_local"][:,0]
        hit = ((steps<n) & np.isin(geom,ids) & (feet>=0) & p["contact_top"]
               & (p["contact_dist_m"]<=0) & (normal>0))
        force = np.zeros((n,2))
        np.add.at(force, (steps[hit], feet[hit]), normal[hit])
    first = np.flatnonzero(force.any(axis=1))
    row["first_positive_pre_s"] = t_pre[first[0]] if first.size else ""
    # All three decisions are attributed to the END of the interval whose measured force completes the test.
    continuous, rolling = round(.04/dt), round(.08/dt)
    minimum = .1*w
    target_ns = .04*minimum
    count = np.vstack((np.zeros(2, dtype=np.int64), np.cumsum(force >= minimum, axis=0)))
    contiguous_hit = np.zeros_like(force, dtype=bool)
    if n >= continuous:
        contiguous_hit[continuous-1:] = (count[continuous:]-count[:-continuous]) == continuous
    for label, eligible, length in (
            ("continuous40", contiguous_hit, continuous),
            ("raw80", integral_force(force, rolling, dt) >= target_ns-1e-10, rolling),
            ("capped80", integral_force(np.minimum(force,minimum), rolling, dt) >= target_ns-1e-10, rolling)):
        i, side, samples = first_hit(eligible, force, length)
        row[label+"_ready_s"] = t_post[i] if i is not None else ""
        row[label+"_foot"] = ("left","right")[side] if side is not None else ""
        row[label+"_positive_samples_in_window"] = samples if i is not None else ""
        if label == "continuous40":
            assert (i is not None) == (int(recorded["alternating_loaded_levels"]) >= 1)
            if i is not None:
                report_pre = float(recorded["milestone_contact_pre_s"].split()[0])
                assert abs(report_pre - t_pre[i]) < .000501
    if row["continuous40_ready_s"] != "":
        assert row["raw80_ready_s"] <= row["capped80_ready_s"] <= row["continuous40_ready_s"]+1e-10
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("height", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    kg = json.loads(MODEL.read_text())["model_total_mass_kg"]
    rows = []
    for source, root, pattern in (("baseline", args.matrix, "M*/M*/result.json"),("height",args.height,"*/result.json")):
        with (PREP/"reward"/(source+"-reward.csv")).open(newline="") as f:
            scores = {row["run_id"]:row for row in csv.DictReader(f)}
        files = sorted(root.glob(pattern))
        assert {f.parent.name for f in files} == scores.keys()
        for f in files:
            rows.append(compare_one(f.parent, source, scores[f.parent.name], kg))
    with args.output.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    main()
