# Author: Codex (IIC)
"""Reconstruct the first physical stair encounter of each lane from accepted contact points."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_contacts import FOOT_NAMES, MIN_TOP_NORMAL_Z


def first_stair_contact_mask(lane, names, ticks, sensors, surfaces, points):
    """Select every positive tread or descending departure-lip contact at the first observed tick."""
    scene = lane["course_geometry"]
    treads = [name for name in scene["surface_names"] if name.startswith(("iic_tread_", "iic_down_tread_"))]
    if "iic_tread_1" not in treads:
        raise ValueError("First tread absent from recorded course")
    is_tread = np.isin(surfaces, [names.index(name) for name in treads])
    is_lip = np.zeros(len(points), dtype=bool)
    if lane["course"] == "down":
        is_lip = ((surfaces == names.index("iic_upper_approach"))
                  & ((points[:, 6] < MIN_TOP_NORMAL_Z) | (sensors >= len(FOOT_NAMES)))
                  & (np.abs(points[:, 1] - scene["geometry"]["start_x_m"]) <= .02))
    raw = (points[:, 0] > 0.) & (is_tread | is_lip)
    first_tick = int(ticks[raw].min()) if raw.any() else None
    return raw & (ticks == first_tick) if first_tick is not None else raw


def terminal_contact_witness(guard, names, links, ticks, sensors, surfaces, points):
    here = ((ticks == guard["accepted_tick"]) & (surfaces == names.index(guard["surface"]))
            & (sensors == links.index(guard["link"])) & (points[:, 0] == guard["normal_n"])
            & np.all(points[:, 1:4] == guard["point_w"], axis=1)
            & np.all(points[:, 4:7] == guard["normal_w"], axis=1))
    if not here.any():
        raise ValueError("Terminal witness absent from the accepted raw contacts")
    return here


def classify_first_contact(lane, names, links, ticks, sensors, surfaces, points):
    """Group every simultaneous positive contact before deciding where the first encounter occurred."""
    at_first = first_stair_contact_mask(lane, names, ticks, sensors, surfaces, points)
    first_tick = int(ticks[at_first][0]) if at_first.any() else None
    first_surfaces = sorted({names[i] for i in surfaces[at_first]})
    later_only = bool(first_surfaces and "iic_tread_1" not in first_surfaces and "iic_upper_approach" not in first_surfaces)
    end = lane["accepted_ticks"]
    guard = lane["support"].get("forbidden_contact")
    collision = lane["outcome"] in ("foot_side_collision", "body_collision")
    if bool(guard) != collision:
        raise ValueError("Inconsistent terminal collision evidence")
    first_collision = False
    if collision:
        if guard["cause"] != lane["outcome"] or guard["accepted_tick"] != end:
            raise ValueError("Terminal contact tick or cause mismatch")
        here = terminal_contact_witness(guard, names, links, ticks, sensors, surfaces, points)
        first_collision = bool((here & at_first).any())
    return dict(slot=lane["slot"], first_stair_contact_tick=first_tick, first_stair_surfaces=first_surfaces,
                first_stair_contact_observed=int(first_tick is not None),
                collision_on_first_stair_contact=int(first_collision),
                first_stair_contact_later_treads_only=int(later_only),
                collision_on_first_stair_contact_later_treads_only=int(first_collision and later_only))


def first_stair_contact_records(lane, names, links, ticks, sensors, surfaces, points):
    mask = first_stair_contact_mask(lane, names, ticks, sensors, surfaces, points)
    events = []
    for i in np.flatnonzero(mask):
        pt, sensor = points[i], sensors[i]
        kind = "nonfoot" if sensor >= len(FOOT_NAMES) else "top" if pt[6] >= MIN_TOP_NORMAL_Z else "side"
        events.append(dict(tick=int(ticks[i]), link=links[sensor], surface=names[surfaces[i]], kind=kind,
                           point_w=pt[1:4].tolist(), normal_w=pt[4:7].tolist(), normal_n=float(pt[0])))
    return events


def analyze(receipt):
    manifest = json.loads(receipt.read_text())
    path = (receipt.parent / manifest["dataset"]["path"]).resolve(strict=True)
    if not path.is_relative_to(receipt.parent.resolve()):
        raise ValueError("Contact file outside the receipt directory")
    with path.open("rb") as data:
        if file_digest(data, "sha256").hexdigest() != manifest["dataset"]["sha256"]:
            raise ValueError("Raw contact file digest mismatch")
        data.seek(0)
        with np.load(data, allow_pickle=False) as archive:
            slots, ticks, sensors, surfaces, points = (archive[k] for k in
                ("contact_slot", "contact_accepted_tick", "contact_sensor_id", "contact_surface_id", "contact_points"))
    lanes = manifest["lanes"]
    names, links = manifest["surface_names"], manifest["terrain_sensor_links"]
    if (links[:len(FOOT_NAMES)] != list(FOOT_NAMES) or points.shape != (len(ticks), 8)
            or any(a.shape != (len(ticks),) for a in (slots, sensors, surfaces))
            or np.any((slots < 0) | (slots >= len(lanes))) or np.any((surfaces < 0) | (surfaces >= len(names)))
            or np.any((sensors < 0) | (sensors >= len(links))) or not np.isfinite(points).all()):
        raise ValueError("Invalid recorded contact columns")
    rows = []
    for slot, lane in enumerate(lanes):
        selected = slots == slot
        ts = ticks[selected]
        if lane["slot"] != slot or np.any((ts < 1) | (ts > lane["accepted_ticks"])):
            raise ValueError("Contact outside the assigned lane or accepted physical ticks")
        rows.append(classify_first_contact(lane, names, links, ts, sensors[selected], surfaces[selected], points[selected]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.receipt), allow_nan=False))
