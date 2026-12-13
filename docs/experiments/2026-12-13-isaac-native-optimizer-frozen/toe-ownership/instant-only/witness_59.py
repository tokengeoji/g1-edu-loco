"""Rebuild the geometrical warning in the original native slot 59 during ticks 1490..1500."""
import json
from hashlib import file_digest
from pathlib import Path
import sys

import numpy as np
from simulation.isaaclab.stair_entry_readiness import _rotate
from simulation.isaaclab.stair_entry_swing_foot import _POINTS,_RADIUS

receipt,out=map(Path,sys.argv[1:])
m=json.loads(receipt.read_bytes());lane=m["lanes"][59]
dataset=receipt.parent/m["dataset"]["path"]
with dataset.open("rb") as f:
    assert file_digest(f,"sha256").hexdigest()==m["dataset"]["sha256"]
with np.load(dataset) as z:
    mask=(z["physics_slot"]==59)&(z["physics_accepted_tick"]>=1490)&(z["physics_accepted_tick"]<=1500)
    ticks=z["physics_accepted_tick"][mask]
    pose=z["physics_foot_pose"][mask]
    load=z["physics_foot_surface_load"][mask]
    foot=pose[:,:,None,:3]+_rotate(pose[:,:,None,3:],_POINTS)
    lip=lane["course_geometry"]["geometry"]["start_x_m"]
    top=lane["course_geometry"]["spawn_floor_z_m"]+lane["rise_m"]
    x=foot[:,:,:,0]+_RADIUS-lip
    zfoot=foot[:,:,:,2]-_RADIUS-top
    rows=[]
    for i,tick in enumerate(ticks):
        band=(x[i]>-.085)&(x[i]<.012)&(zfoot[i]<.013)
        flight=load[i,:,:,0].sum(axis=1)==0
        rows.append(dict(tick=int(tick),max_forefoot_offset_m=x[i].max(axis=1).tolist(),
                         toe_sphere_clearance_m=zfoot[i,:,4].tolist(),contact_free=flight.tolist(),
                         low_hazard_foot=(band.any(axis=1)&flight).tolist()))
    out.write_text(json.dumps(dict(receipt=str(receipt),dataset_sha256=m["dataset"]["sha256"],slot=59,rows=rows),indent=2)+"\n")
