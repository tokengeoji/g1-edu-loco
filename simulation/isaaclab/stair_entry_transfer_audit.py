# Author: Codex (IIC)
"""Check whether the claimed foot still supports the FIRST tread at the transfer decision."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_course import MAX_SUPPORT_SLIP, SUPPORT_STEPS
from simulation.isaaclab.stair_episode_archive import file_sha256


def assess_claim(loads, accepted_ticks, surfaces, foot, tick, min_load):
    row = int(np.searchsorted(accepted_ticks, tick))
    if row >= len(accepted_ticks) or accepted_ticks[row] != tick:
        raise ValueError("Transfer decision lacks its physical state")
    first = surfaces.index("iic_tread_1")
    force, speed_force = loads[:row+1, foot, first, 1:].T
    supported = (force >= min_load) & (speed_force <= MAX_SUPPORT_SLIP * force)
    active = np.flatnonzero(loads[row, foot, :, 1] >= min_load)
    enough = len(supported) >= SUPPORT_STEPS
    valid = bool(enough and supported[-SUPPORT_STEPS:].all())
    previously = bool(enough and np.any(np.convolve(supported.astype(int), np.ones(SUPPORT_STEPS, int), "valid") == SUPPORT_STEPS))
    status = ("verified_current" if valid else "late_after_first_foot_left" if previously else "unverified_same_foot")
    if enough and not np.array_equal(accepted_ticks[row-SUPPORT_STEPS+1:row+1], np.arange(tick-SUPPORT_STEPS+1,tick+1)):
        raise ValueError("Noncontiguous transfer witness")
    return dict(status=status, first_tread_qualified_window_ending_at_claim=valid,
                any_qualified_same_foot_first_tread_window_by_claim=previously,
                first_tread_qualified_ticks_in_trailing_window=int(supported[-SUPPORT_STEPS:].sum()),
                first_tread_load_at_claim_n=float(force[-1]),
                first_tread_min_load_in_trailing_window_n=float(force[-SUPPORT_STEPS:].min()),
                loaded_surfaces_at_claim=[surfaces[i] for i in active])


def audit(receipt_file):
    receipt_file = receipt_file.resolve(strict=True)
    m = json.loads(receipt_file.read_text())
    raw = receipt_file.parent / m["dataset"]["path"]
    if (file_sha256(receipt_file) != receipt_file.parent.name or file_sha256(raw) != m["dataset"]["sha256"]
            or m["status"] != "recorded" or m["archive_kind"] != "all_started_episodes" or m["physics_dt_s"] != .002):
        raise ValueError("Unsealed transfer evidence")
    with np.load(raw, allow_pickle=False) as a:
        slot = a["action_slot"]
        phase, foot, clock = (a["action_"+key] for key in ("entry_phase", "entry_swing_foot", "episode_tick"))
        ps, pt, loads = (a["physics_"+key] for key in ("slot", "accepted_tick", "foot_surface_load"))
    claims = []
    for i, lane in enumerate(m["lanes"]):
        hits = np.flatnonzero((slot == i) & (phase == b"traverse"))
        if not len(hits):
            continue
        j = hits[0]
        decision = int(clock[j])
        side = int(foot[j])
        if side not in (0, 1) or lane["slot"] != i:
            raise ValueError("Unknown transfer foot or lane")
        s = ps == i
        verdict = assess_claim(loads[s], pt[s], m["surface_names"], side, decision, lane["support"]["support_threshold_n"])
        claims.append(dict(slot=i, course=lane["course"], rise_m=lane["rise_m"], going_m=lane["going_m"],
                           claim_tick=decision, foot=("left", "right")[side], outcome=lane["outcome"], **verdict))
    return dict(run_id=m["run_id"], mode=m["policy_mode"], checkpoint_sha256=m["checkpoint_sha256"],
                seed=m["seed"], receipt_sha256=receipt_file.parent.name, dataset_sha256=m["dataset"]["sha256"],
                receipt=str(receipt_file), attempts=len(m["lanes"]), claims=len(claims),
                status_counts=dict(Counter(r["status"] for r in claims)), events=claims)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.receipt)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
