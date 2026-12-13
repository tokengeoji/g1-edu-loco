"""Locate first physical and effective command differences for the three primary outcome changes."""
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
SIGNALS=("physics_q","physics_torso_pose","action_requested_command","action_command","action_raw_action")

def read_panel(path):
    meta=json.loads(path.read_bytes())
    binary=path.parent/meta["dataset"]["path"]
    with binary.open("rb") as source:
        assert file_digest(source,"sha256").hexdigest()==meta["dataset"]["sha256"]
    with np.load(binary,allow_pickle=False) as z:
        lanes={}
        for slot in (31,32,45):
            lanes[slot]={k:z[k][z[k.split("_",1)[0]+"_slot"]==slot] for k in (*SIGNALS,"physics_accepted_tick","action_episode_tick")}
            lanes[slot]["initial_state"]=meta["lanes"][slot]["initial_state"]
    return lanes

def first(left,right,clock):
    n=min(len(left),len(right))
    mask=np.any(left[:n].reshape(n,-1)!=right[:n].reshape(n,-1),axis=1)
    found=np.flatnonzero(mask)
    return int(clock[found[0]]) if len(found) else None

if __name__=="__main__":
    original=json.loads((ROOT/"operator-paired.json").read_text())
    before,after=map(read_panel,map(Path,original["receipts"]))
    result={}
    for slot in before:
        a,b=before[slot],after[slot]
        assert a["initial_state"]==b["initial_state"]
        row={}
        for k in SIGNALS:
            clock="physics_accepted_tick" if k.startswith("physics") else "action_episode_tick"
            n=min(len(a[clock]),len(b[clock]))
            np.testing.assert_array_equal(a[clock][:n],b[clock][:n])
            row[k]=first(a[k],b[k],a[clock])
        result[slot]=row
    dest=ROOT/"operator-timing-witness.json"
    dest.write_text(json.dumps(dict(sha256=original["datasets_sha256"],first_changed_tick=result),indent=2)+"\n")
    print(result)
