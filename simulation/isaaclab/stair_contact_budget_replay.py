# Author: Codex (IIC)
"""Count strict terminal contacts eligible for a short training continuation on the same prefix."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_contact_curriculum import BoundedContact
from simulation.isaaclab.stair_course import Contact


def replay(panel, training):
    data = json.loads(panel.read_text())
    receipt_path = training / "partial-traces" / data["raw"]["receipt_path"]
    rec = json.loads(receipt_path.read_text())
    raw = receipt_path.parent / rec["dataset"]["path"]
    with raw.open("rb") as stream:
        if file_digest(stream,"sha256").hexdigest()!=rec["dataset"]["sha256"]:
            raise ValueError("Physical trace checksum mismatch")
    with np.load(raw,allow_pickle=False) as trace:
        slots,ticks,sensors,points = (trace["contact_"+name] for name in ("slot","accepted_tick","sensor_id","points"))
    counts=Counter()
    cases=[]
    for lane in rec["lanes"]:
        cause=lane["outcome"]
        if cause not in ("foot_side_collision","loaded_foot_slip"):
            continue
        slot,t=lane["slot"],lane["accepted_ticks"]
        select=(slots==slot)&(ticks==t)&(points[:,0]>0)
        pts,links=points[select],sensors[select]
        contacts=[Contact("",int(body),float(row[0]),0.,bool(row[6]>=.95),normal_w=row[4:7]) for row,body in zip(pts,links) if body<2]
        slip=lane["support"]["slip_violation"]
        edge,slide,lateral=BoundedContact().observe(t,contacts,bool((links>=2).any()),slip)
        eligible=edge if cause=="foot_side_collision" else slide
        counts[f"{cause}_strict"]+=1
        counts[f"{cause}_could_continue"]+=bool(eligible)
        cases.append(dict(slot=slot,cause=cause,tick=t,eligible=bool(eligible),lateral_normal_force_n=lateral,
                          slip_witness=slip))
    return dict(source=str(raw),sha256=rec["dataset"]["sha256"],counts=dict(counts),cases=cases,
                exposure="Eligibility at the archived cutoff only; no counterfactual completions.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("panel","training","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(replay(a.panel,a.training),indent=2)+"\n")
