# Author: Codex (IIC)
"""Read the last accepted torso pose strictly before the first contact of each Isaac trial."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_first_contact import analyze


def measure(receipt, output):
    contacts = analyze(receipt)  # checks the compressed archive against the receipt's SHA-256
    meta = json.loads(receipt.read_text())
    rows = []
    with np.load(receipt.parent / meta["dataset"]["path"]) as archive:
        slots = archive["physics_slot"]
        ticks = archive["physics_accepted_tick"]
        poses = archive["physics_torso_pose"]
    for lane, first in zip(meta["lanes"], contacts, strict=True):
        tick = first["first_stair_contact_tick"]
        row = dict(slot=lane["slot"], course=lane["course"], rise_m=lane["rise_m"], going_m=lane["going_m"],
                   first_tick=tick, collision_on_first=first["collision_on_first_stair_contact"],
                   safe_complete=lane["outcome"] == "complete", terminal=lane["outcome"],
                   pre_y_m=None, pre_yaw_deg=None)
        if tick is not None and tick > 1:
            pose, = poses[(slots == lane["slot"]) & (ticks == tick - 1)]
            w, x, y, z = map(float, pose[3:])
            row.update(pre_y_m=float(pose[1]) - lane["lane_world_y_m"],
                       pre_yaw_deg=math.degrees(math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))))
        rows.append(row)
    with output.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.receipt, args.output)
