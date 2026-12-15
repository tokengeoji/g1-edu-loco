# Author: Codex (IIC)
"""Recount all three immutable strict panels using the training support window."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_contacts import MIN_TOP_NORMAL_Z
from simulation.isaaclab.stair_course import Contact, Course, MIN_SUPPORT_BODYWEIGHT
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_stable_reward import StableProgress


def replay(receipt_path, baseline):
    receipt = json.loads(receipt_path.read_text())
    dataset = receipt_path.parent / receipt["dataset"]["path"]
    assert receipt_path.parent.name == file_sha256(receipt_path)
    assert file_sha256(dataset) == receipt["dataset"]["sha256"]
    assert file_sha256(Path(receipt["checkpoint_path"])) == receipt["checkpoint_sha256"]
    assert len(receipt["lanes"]) == len(baseline) == 75 and receipt["physics_dt_s"] == .002
    columns = ("physics_slot", "physics_accepted_tick", "physics_foot_surface_load",
               "contact_slot", "contact_sensor_id", "contact_surface_id", "contact_points", "contact_accepted_tick")
    with np.load(dataset, allow_pickle=False) as f:
        data = {key: f[key] for key in columns}
    names = receipt["surface_names"]
    rows = []
    for lane, pinned in zip(receipt["lanes"], baseline, strict=True):
        slot, ticks = lane["slot"], lane["accepted_ticks"]
        support = lane["support"]
        assert int(pinned["slot"]) == slot and pinned["outcome"] == lane["outcome"]
        assert int(pinned["ordered"]) == support["ascent_levels"] + support["descent_levels"]
        course = Course(lane["course"], lane["rise_m"], going_m=lane["going_m"])
        course.collider_geometry = lane["course_geometry"]["collider_geometry"]
        weight = support["support_threshold_n"] / MIN_SUPPORT_BODYWEIGHT
        progress = StableProgress(course, weight)
        physics = data["physics_slot"] == slot
        assert np.array_equal(data["physics_accepted_tick"][physics], np.arange(1, ticks + 1))
        top = ((data["contact_slot"] == slot) & (data["contact_sensor_id"] < 2)
               & (data["contact_points"][:, 0] > 0) & (data["contact_points"][:, 6] >= MIN_TOP_NORMAL_Z))
        p = data["contact_points"][top].astype(np.float64)
        idx = (data["contact_accepted_tick"][top]-1, data["contact_sensor_id"][top], data["contact_surface_id"][top])
        shape = (ticks, 2, len(names))
        bins = np.ravel_multi_index(idx, shape)
        def grouped(v):
            return np.bincount(bins, weights=v, minlength=np.prod(shape)).reshape(shape)
        source = data["physics_foot_surface_load"][physics]
        normal = grouped(p[:, 0])
        np.testing.assert_allclose(normal, source[..., 1], rtol=1e-6, atol=1e-5)
        vertical = p[:, 0] * p[:, 6]
        fz, mx, my = (grouped(v) for v in (vertical, vertical * p[:, 1], vertical * p[:, 2]))
        route_ids = [names.index(s) for s in progress.route]
        active = (fz[:, :, route_ids] >= .35 * weight).any(axis=(1, 2))
        if lane["outcome"] not in ("complete", "deadline", "hardware_limit_exceeded"):
            active[-1] = False
        previous = -2
        crossing_s = support["upper_crossed_s"]
        for t in np.flatnonzero(active):
            if t != previous + 1:
                for window in progress.windows:
                    window.clear()
            previous = t
            contacts = []
            for foot, s in zip(*np.nonzero(normal[t])):
                n, z = normal[t, foot, s], fz[t, foot, s]
                # These moments and force-weighted material speed are exactly the
                # inputs consumed by StableProgress for all top points in the group.
                contacts.append(Contact(names[s], foot, n, source[t, foot, s, 2]/n, True,
                                        (mx[t, foot, s]/z, my[t, foot, s]/z, 0.),
                                        (0., 0., z/n)))
            cross = crossing_s is not None and t + 1 >= round(crossing_s / .002)
            progress.observe(contacts, cross)
        rows.append(dict(slot=slot, course=course.kind, rise=course.rise_m, going=course.going_m,
                         legacy_levels=int(pinned["ordered"]), reached=progress.level,
                         first_tread=bool(int(pinned["first_tread"])), departure_lip=bool(int(pinned["departure_lip"])),
                         safe=bool(int(pinned["safe"])), lateral_mae_m=float(pinned["lateral_mae_m"]),
                         yaw_mae_deg=float(pinned["yaw_mae_deg"]), outcome=lane["outcome"]))
    return dict(receipt_sha256=file_sha256(receipt_path), dataset_sha256=receipt["dataset"]["sha256"],
                checkpoint_sha256=receipt["checkpoint_sha256"], lanes=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    conditions = Path(__file__).resolve().parent.parent / "2026-12-13-stable-step" / "conditions.csv"
    with conditions.open() as f:
        baseline = list(csv.DictReader(f))
    result = {}
    for policy in ("public", "ppo340", "ppo345"):
        receipt, = (args.archives / policy / "partial-traces/all-rollouts").glob("*/receipt.json")
        result[policy] = replay(receipt, [r for r in baseline if r["policy"] == policy])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
