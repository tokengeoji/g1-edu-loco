"""Audit original non-slip endings for previously unflagged displacement on the saved prefix."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simulation.isaaclab.stair_contact_motion import LEGACY, MATERIAL
from simulation.isaaclab.stair_slip import DT, LoadedFootSlip


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def audit(row):
    path = Path(row["receipt"])
    if digest(path) != row["receipt_sha256"]:
        raise ValueError("Changed archive receipt")
    data = json.loads(path.read_text())
    raw = path.parent / data["dataset"]["path"]
    checksum = digest(raw)
    if checksum != data["dataset"]["sha256"]:
        raise ValueError("Changed archived physical dataset")
    lane, = [lane for lane in data["lanes"] if lane["course"]=="up" and lane["rise_m"]==.05 and lane["going_m"]==.26]
    if lane["outcome"] != row["outcome"] or lane["outcome"] == "loaded_foot_slip":
        raise ValueError("Prior negative cohort changed")
    slot = lane["slot"]
    with np.load(raw, allow_pickle=False) as z:
        mask = z["physics_slot"] == slot
        old = z["physics_foot_surface_load"][mask].sum(axis=2)
        poses = np.concatenate(([lane["initial_state"]["foot_pose"]], z["physics_foot_pose"][mask]))
        cmask = z["contact_slot"] == slot
        points, foot, t = [z[k][cmask] for k in ("contact_points","contact_sensor_id","contact_accepted_tick")]
        ticks = z["physics_accepted_tick"][mask]
    if not np.array_equal(ticks,np.arange(1,lane["accepted_ticks"]+1)):
        raise ValueError("Discontinuous archived physics")
    good = (points[:, 0] > 0) & (points[:, 6] >= .95) & (foot < 2)
    rows, foot, t = points[good], foot[good], t[good]
    p0, p1 = poses[t-1,foot], poses[t,foot]
    def rotations(x):
        return Rotation.from_quat(x[:,[4,5,6,3]])
    local = rotations(p1).inv().apply(rows[:,1:4] - p1[:,:3])
    delta = rows[:,1:4] - (p0[:,:3] + rotations(p0).apply(local))
    tangential = delta - rows[:,4:7] * (delta * rows[:,4:7]).sum(axis=1, keepdims=True)
    loads, weighted = np.zeros((len(ticks),2)), np.zeros((len(ticks),2))
    np.add.at(loads, (t-1,foot), rows[:,0])
    np.add.at(weighted, (t-1,foot), rows[:,0]*np.linalg.norm(tangential,axis=1)/DT)
    np.testing.assert_allclose(loads,old[...,1],rtol=1e-6,atol=1e-4)
    prior, material = LoadedFootSlip(LEGACY), LoadedFootSlip(MATERIAL)
    for i,tick in enumerate(ticks):
        threshold = lane["support"]["support_threshold_n"]
        prior.observe(int(tick),old[i,:,1],old[i,:,2],threshold)
        material.observe(int(tick),loads[i],weighted[i],threshold)
    if (prior.witness or {}).get("accepted_tick") != (lane["support"]["slip_violation"] or {}).get("accepted_tick"):
        raise ValueError("Historical monitor does not reproduce archived witness")
    return dict(rollout=row["rollout"], receipt=str(path), receipt_sha256=row["receipt_sha256"],
                dataset_sha256=checksum, old_terminal=lane["outcome"], accepted_ticks=len(ticks),
                legacy_witness=prior.witness, material_witness=material.witness)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inventory", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    rows = [r for r in json.loads(args.inventory.read_text()) if r["outcome"] != "loaded_foot_slip"]
    with ThreadPoolExecutor(max_workers=3) as workers:
        results = list(workers.map(audit, rows))
    missed = [r for r in results if r["material_witness"] is not None and r["legacy_witness"] is None]
    prior = [r for r in results if r["legacy_witness"] is not None]
    coincident = [r for r in missed if r["material_witness"]["accepted_tick"] == r["accepted_ticks"]]
    out = dict(episodes=len(rows), former_terminal_counts=dict(Counter(r["old_terminal"] for r in results)),
               previously_unflagged=len(missed), predated_original_terminal=len(missed)-len(coincident),
               at_original_terminal=len(coincident), coincident_legacy_witnesses=len(prior), cases=results)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(args.out)
