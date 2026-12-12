# Author: Codex (IIC)
"""Audit the last 100 ms of sensed images and applied targets strictly before first contact."""
import argparse
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_first_contact import analyze


def span(values):
    return dict(min=int(min(values)), median=float(np.median(values)), max=int(max(values)))


def audit(path):
    record = json.loads(path.read_text())
    first = analyze(path)
    with np.load(path.parent / record["dataset"]["path"], allow_pickle=False) as archive:
        slot, action_tick, targets, image_ticks = [archive["action_" + n] for n in
            ("slot", "episode_tick", "applied_target", "depth_history_frame_ticks")]
        ds, dt = archive["depth_slot"], archive["depth_exposure_tick"]
        ps, pt = archive["physics_slot"], archive["physics_accepted_tick"]
    samples = []
    for lane in first:
        t = lane["first_stair_contact_tick"]
        i = lane["slot"]
        if t is None or t < 51:
            continue
        decisions = np.flatnonzero(slot == i)
        ticks = action_tick[decisions]
        if not np.array_equal(ticks, np.arange(len(ticks)) * 10):
            raise ValueError("Discontinuous 50 Hz decision stream")
        idx = np.flatnonzero((ticks >= t-50) & (ticks < t))
        events = decisions[idx]
        previous = decisions[idx-1]
        if idx.min() == 0 or not np.all(np.isfinite(targets[events])):
            raise ValueError("Missing valid target preceding the observation window")
        depth_ticks = dt[ds == i]
        sampled = depth_ticks[(t-50 <= depth_ticks) & (depth_ticks < t)]
        used = image_ticks[events].max(axis=1)
        if np.any(used > ticks[idx]) or not np.isin(used, depth_ticks).all():
            raise ValueError("Inference referenced an unseen exposure")
        physics = pt[(ps == i) & (pt >= t-50) & (pt < t)]
        if not np.array_equal(physics, np.arange(t-50, t)):
            raise ValueError("Missing accepted physics tick")
        changed_joints = np.abs(targets[events] - targets[previous]) > 1e-6
        samples.append((len(idx), len(sampled), len(np.unique(used)), int(changed_joints.any(axis=1).sum()),
                        int(changed_joints.any(axis=0).sum()), len(physics)))
    if not samples:
        raise ValueError("No complete pre-contact window")
    labels = ("policy_decisions", "new_camera_exposures", "distinct_latest_exposures_used_by_actor",
              "decisions_changing_target", "distinct_joints_changing_target", "accepted_physics_samples")
    return dict(dataset_sha256=record["dataset"]["sha256"], checkpoint_sha256=record["checkpoint_sha256"],
                courses=len(record["lanes"]), first_contacts_with_100ms_window=len(samples),
                window_ms=100, target_change_threshold_rad=1e-6, per_lane={k:span(v) for k,v in zip(labels,zip(*samples))})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(audit(args.receipt),indent=2,allow_nan=False)+"\n")
