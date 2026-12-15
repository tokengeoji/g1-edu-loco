# Author: Codex (IIC)
"""Quantify how much common physical trajectory survives in independent frozen detector evaluations."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_slip_history_inputs import digest
from simulation.isaaclab.stair_train import replace_json


def compare(study):
    arms=("prior-twist-v1","material-displacement-v2")
    stages=[]
    for arm in arms:
        seal=json.loads((study/f"frozen-{arm}"/"verified.json").read_text())
        receipt=Path(seal["receipt"])
        m=json.loads(receipt.read_text())
        data=receipt.parent/m["dataset"]["path"]
        if digest(data)!=seal["dataset_sha256"] or digest(receipt)!=seal["receipt_sha256"]:
            raise ValueError("Unsealed fixed panel")
        stages.append((seal,m,data))
    for key in ("checkpoint_sha256","seed","rollout","update"):
        if stages[0][0][key]!=stages[1][0][key]:
            raise ValueError("Mismatched frozen policy or command seed")
    columns={}
    for _,_,file in stages:
        with np.load(file,allow_pickle=False) as z:
            columns[file]={k:z[k] for k in ("physics_slot","physics_accepted_tick","physics_q","physics_torso_pose",
                                           "physics_foot_pose","action_slot","action_command","action_raw_action","action_depth_history_sha256")}
    rows=[]
    for i in range(75):
        orig,new=(r["lanes"][i] for _,r,_ in stages)
        score=dict(slot=i,course=orig["course"],rise_m=orig["rise_m"],going_m=orig["going_m"],prior_outcome=orig["outcome"],material_outcome=new["outcome"])
        if orig["initial_state"]!=new["initial_state"]:
            raise ValueError("Initial physical states differ")
        arrays=list(columns.values())
        for prefix,fields in (("physics",("q","torso_pose","foot_pose")),("action",("command","raw_action","depth_history_sha256"))):
            indices=[np.flatnonzero(a[prefix+"_slot"]==i) for a in arrays]
            n=min(map(len,indices))
            score[prefix+"_common_rows"]=n
            for field in fields:
                key=prefix+"_"+field
                x,y=[a[key][ids[:n]] for a,ids in zip(arrays,indices)]
                if field=="depth_history_sha256":
                    same=(x==y).all(axis=1)
                    score["identical_depth_rows"]=int(same.sum())
                    continue
                err=np.abs(x-y).reshape(n,-1).max(axis=1)
                bad=np.flatnonzero(err>1e-4)
                score[key]=dict(bit_identical_rows=int((err==0).sum()),peak=float(err.max()),
                                first_row_over_1e_4=None if not len(bad) else int(bad[0]+(1 if prefix=="physics" else 0)))
        rows.append(score)
    transitions=Counter((r["prior_outcome"],r["material_outcome"]) for r in rows)
    good=lambda x: all(x["physics_"+k]["first_row_over_1e_4"] is None for k in ("q","torso_pose","foot_pose"))
    result=dict(n=75,identical_initial_states=75,common_physical_prefix_within_1e_4=sum(good(r) for r in rows),
                terminal_reason_transitions={a+" -> "+b:n for (a,b),n in transitions.items()},rows=rows)
    replace_json(study/"frozen-trajectory-comparison.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    compare(p.parse_args().study)
