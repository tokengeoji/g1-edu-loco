# Author: Codex (IIC)
"""Score anchored sampled episodes and frozen-policy panels with explicit source and pairing coverage."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_slip_history_inputs import digest
from simulation.isaaclab.stair_train import replace_json

ARMS = ("prior-twist-v1", "material-displacement-v2")


def count(rows):
    outcome = dict(n=len(rows),stable_first_support=sum(r["first_stable_support"] for r in rows),
                   all_four_ordered=sum(r["all_four_ordered"] for r in rows),safe_complete=sum(r["safe_complete"] for r in rows),
                   first_collision=sum(r["first_collision"] for r in rows), outcomes=dict(Counter(r["outcome"] for r in rows)))
    if rows and all("first_stair_observed" in r for r in rows):
        outcome["reached_first_stair"] = reached = sum(r["first_stair_observed"] for r in rows)
        outcome["first_collision_per_reached"] = outcome["first_collision"]/reached if reached else None
    return outcome


def physical_hit(receipt):
    # The original 94 are ascending. First measured contact with any tread can be
    # distinguished from an approach-only failure using the native contact-point stream.
    surfaces=receipt["surface_ids"]
    with np.load(receipt["archive"],allow_pickle=False) as raw:
        ids=raw.get("point_sensor_surface")
        if ids is None:
            return False
        points=raw["point_rows"]
        mask=np.isin(ids[:,1],[v for k,v in surfaces.items() if "tread" in k]) & (points[:,0]>0)
        if not mask.any():
            return False
        tick=int(raw["point_tick"][mask].min())
    return receipt["outcome"] in ("foot_side_collision","body_collision") and receipt["endpoint_tick"]==tick


def history(study):
    source={r["rollout"]:r for r in json.loads((study/"cases-index.json").read_text())}
    arm_rows={}
    for arm in ARMS:
        rows={}
        for path in sorted((study/f"historical-{arm}").glob("*.json")):
            r=json.loads(path.read_text())
            n=r["rollout"]
            if (digest(Path(r["archive"]))!=r["archive_sha256"] or r["detector"]!=arm
                    or r["dataset_sha256"]!=source[n]["dataset_sha256"] or r["checkpoint_sha256"]!=source[n]["checkpoint_sha256"]):
                raise ValueError("Historical trial identifiers differ")
            r["category"]=source[n]["category"]
            r["first_collision"]=physical_hit(r)
            rows[n]=r
        arm_rows[arm]=rows
    paired=[]
    common=sorted(set.intersection(*(set(v) for v in arm_rows.values())))
    for i in common:
        a,b=[rows[i] for rows in arm_rows.values()]
        for field in ("sim_group","sim_slot","sim_lane_y_m","continuation_rng_seed","reset_delta","checkpoint_sha256","original_seed"):
            if a[field]!=b[field]:
                raise ValueError(f"Unmatched {field} for rollout {i}")
        with np.load(a["archive"],allow_pickle=False) as x,np.load(b["archive"],allow_pickle=False) as y:
            k=min(len(x["tick"]),len(y["tick"]))
            xq,yq=x["q"][:k],y["q"][:k]
            xfoot,yfoot=x["foot_pose"][:k],y["foot_pose"][:k]
            xt,yt=x["torso_pose"][:k],y["torso_pose"][:k]
            eq=np.stack([np.abs(f-g).reshape(k,-1).max(axis=1) for f,g in ((xq,yq),(xfoot,yfoot),(xt,yt))])
            bad=np.flatnonzero((eq>1e-4).any(axis=0))
            ka=min(len(x["decision_tick"]),len(y["decision_tick"]))
            cmds=np.array_equal(x["command"][:ka],y["command"][:ka])
        paired.append(dict(rollout=i,category=source[i]["category"],common_ticks=k,
                           first_pair_tick_over_1e_4=None if not len(bad) else int(bad[0]+1),
                           max_q_foot_torso_error=eq.max(axis=1).tolist(),commands_identical_to_first_terminal=bool(cmds),
                           legacy_outcome=a["outcome"],material_outcome=b["outcome"]))
    stats={}
    for arm,d in arm_rows.items():
        stats[arm]={}
        for key in ("all","both","neither","post_only","displacement_only"):
            cut=[r for r in d.values() if key=="all" or r["category"]==key]
            stats[arm][key]=dict(**count(cut),required=sum(key=="all" or q["category"]==key for q in source.values()),
                original_slip_reason_reproduced=sum(r["outcome"]=="loaded_foot_slip" for r in cut),
                original_terminal_tick_and_reason=sum(r["outcome"]=="loaded_foot_slip" and r["endpoint_tick"]==r["original_endpoint_tick"] for r in cut),
                past_historical_endpoint=sum(r["continued_physics_ticks_after_original"]>0 for r in cut),
                reached_original_endpoint=sum(r["endpoint_tick"]>=r["original_endpoint_tick"] for r in cut),
                historical_prefix_verified_within_1e_4=sum(r["prefix_to_historical_endpoint_within_1e_4"] for r in cut),
                reset_max_error=max((max(r["initial_max_abs_error_by_field"].values()) for r in cut),default=None))
    out=dict(cohort=94,completed_arms={k:len(rows) for k,rows in arm_rows.items()},fully_complete=len(common)==94,by_arm=stats,
             pair_prefix_same_within_1e_4=sum(x["first_pair_tick_over_1e_4"] is None for x in paired),paired=paired)
    replace_json(study/"historical-comparison.json",out)


def frozen(study):
    from simulation.isaaclab.stair_entry_evaluation_score import grade
    results={}
    source={}
    for arm in ARMS:
        root=study/f"frozen-{arm}"
        if not (root/"verified.json").is_file():
            continue
        cells,src=grade(root)
        if src["update"]!=265 or src["seed"]!=31001 or src["rollout"]!=0:
            raise ValueError("Wrong frozen checkpoint or command schedule")
        m=json.loads(Path(src["receipt"]).read_text())
        for c,l in zip(cells,m["lanes"],strict=True):
            up,down=l["support"]["ascent_levels"],l["support"]["descent_levels"]
            c["all_four_ordered"]=bool((l["course"]=="up" and up==4) or (l["course"]=="down" and down==4)
                                      or (l["course"]=="continuous" and up==4 and down==4))
            c["first_stable_support"]=c["stable_first_support"]
        results[arm]=cells
        source[arm]={k:src[k] for k in ("update","seed","rollout","checkpoint_sha256","receipt","dataset_sha256","receipt_sha256")}
    grouped={arm:{key:count([c for c in cells if key=="overall" or c["course"]==key])
                  for key in ("overall","up","down","continuous")} for arm,cells in results.items()}
    initial={}
    if len(results)==2:
        a,b=results.values()
        if source[ARMS[0]]["checkpoint_sha256"]!=source[ARMS[1]]["checkpoint_sha256"]:
            raise ValueError("Different frozen checkpoint")
        for field in ("initial_physics_sha256","initial_body_sha256","initial_depth_sha256"):
            initial[field]=sum(x[field]==y[field] for x,y in zip(a,b,strict=True))
        if initial["initial_physics_sha256"]!=75:
            raise ValueError("Different frozen physical starting states")
    replace_json(study/"frozen-detector-comparison.json",dict(fully_complete=len(results)==2,source=source,stats=grouped,
                 identical_initials=initial,lanes={k:[{f:r[f] for f in ("slot","course","rise_m","going_m","first_collision",
                      "first_stair_observed","first_stable_support","all_four_ordered","safe_complete","outcome","terminal_tick")} for r in entries]
                                                   for k,entries in results.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("--part",choices=("history","frozen"),required=True)
    args=p.parse_args()
    (history if args.part=="history" else frozen)(args.study)
