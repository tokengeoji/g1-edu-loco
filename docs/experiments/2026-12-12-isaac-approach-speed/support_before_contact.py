# Author: Codex (IIC)
"""Read the physical support immediately before the first stair encounter in a sealed Isaac rollout."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median

import numpy as np

from simulation.isaaclab.stair_course import MAX_SUPPORT_SLIP, PHYSICS_DT, SUPPORT_STEPS
from simulation.isaaclab.stair_first_contact import classify_first_contact, first_stair_contact_mask


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def describe(receipt):
    record = json.loads(receipt.read_text())
    if record["physics_dt_s"] != PHYSICS_DT or record["foot_surface_load_features"] != [
        "normal_n", "top_normal_n", "top_normal_times_slip_n_m_s"
    ]:
        raise ValueError("Unrecognized physics clock or load features")
    path = receipt.parent / record["dataset"]["path"]
    if sha(path) != record["dataset"]["sha256"]:
        raise ValueError("Dataset digest mismatch")
    with np.load(path, allow_pickle=False) as raw:
        slot, tick, load, torso = [raw["physics_" + k] for k in ("slot","accepted_tick","foot_surface_load","torso_pose")]
        cs, ct, link, surface, points = [raw["contact_" + k] for k in
                                         ("slot", "accepted_tick", "sensor_id", "surface_id", "points")]
    events = []
    for lane in record["lanes"]:
        i = lane["slot"]
        indices = np.flatnonzero(slot == i)
        if not np.array_equal(tick[indices], np.arange(1, lane["accepted_ticks"] + 1)):
            raise ValueError("Missing accepted tick")
        subset = cs == i
        ticks, links, surfaces, p = ct[subset], link[subset], surface[subset], points[subset]
        at_first = first_stair_contact_mask(lane, record["surface_names"], ticks, links, surfaces, p)
        first = classify_first_contact(lane, record["surface_names"], record["terrain_sensor_links"],
                                       ticks, links, surfaces, p)
        end = first["first_stair_contact_tick"]
        sensors = np.unique(links[at_first]).tolist()
        row = dict(slot=i, course=lane["course"], rise_m=lane["rise_m"], going_m=lane["going_m"],
                   first_tick=end, first_collision=bool(first["collision_on_first_stair_contact"]),
                   terminal=lane["outcome"], terminal_tick=lane["accepted_ticks"], opposite_supported=None)
        if end is not None and end > SUPPORT_STEPS and len(sensors) == 1 and sensors[0] in (0, 1):
            # Samples [t-40 ms, t) exclude the collision impulse at the first contact.
            before = indices[end - SUPPORT_STEPS - 1:end - 1]
            other = 1 - sensors[0]
            top, weighted = load[before, other, :, 1:].sum(axis=1).T
            clean = (top >= lane["support"]["support_threshold_n"]) & (weighted <= MAX_SUPPORT_SLIP * top)
            y = float(torso[before[-1], 1]) - lane["lane_world_y_m"]
            row.update(opposite_supported=bool(clean.all()), torso_pre_y_m=y)
        events.append(row)
    summary = dict(total=len(events),
                   terminal_before_first_scheduled_stop=sum(e["terminal_tick"] < 2950 for e in events),
                   latest_terminal_s=PHYSICS_DT * max(e["terminal_tick"] for e in events),
                   by_encounter={})
    for key in ("collision", "clean", "unreached"):
        group = [e for e in events if ("unreached" if e["first_tick"] is None else
                 "collision" if e["first_collision"] else "clean") == key]
        usable = [e for e in group if e["opposite_supported"] is not None]
        summary["by_encounter"][key] = dict(attempts=len(group), opposite_evaluable=len(usable),
            opposite_supported_for_40ms=sum(e["opposite_supported"] for e in usable),
            precontact_y_median_m=median([e["torso_pre_y_m"] for e in usable]) if usable else None,
            terminals=dict(Counter(e["terminal"] for e in group)))
    return dict(receipt_sha256=sha(receipt), dataset_sha256=record["dataset"]["sha256"],
                checkpoint_sha256=record["checkpoint_sha256"], summary=summary, rows=events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(describe(args.receipt), indent=2, allow_nan=False) + "\n")
