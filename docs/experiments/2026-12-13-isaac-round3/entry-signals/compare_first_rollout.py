"""Find first differences on paired sampled rollouts from identical PPO 325 weights."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_dense_audit import digest


def load(training):
    update = next(json.loads(line) for line in (training/"progress.jsonl").read_text().splitlines()
                  if json.loads(line).get("event") == "ppo_update" and json.loads(line)["ppo_updates"]==326)
    a=update["episode_archive"]
    receipt=training/"partial-traces"/a["receipt_path"]
    meta=json.loads(receipt.read_text())
    assert digest(receipt)==a["receipt_sha256"] and meta["policy_mode"]=="ppo_sample"
    raw=receipt.parent/meta["dataset"]["path"]
    assert digest(raw)==meta["dataset"]["sha256"]
    with np.load(raw,allow_pickle=False) as z:
        cols={k:z[k] for k in ("action_slot","action_episode_tick","action_requested_command","action_command","action_body_history",
                  "action_behavior_mean","action_depth_history_sha256","action_raw_action","action_applied_target","physics_slot",
                  "physics_accepted_tick","physics_foot_surface_load","physics_q","physics_dq","physics_torso_pose","physics_applied_torque",
                  "physics_foot_pose","depth_slot","depth_exposure_tick","depth_processed","contact_slot","contact_accepted_tick",
                  "contact_sensor_id","contact_surface_id","contact_points")}
    return update,receipt,meta,cols


def compare(parent,child):
    runs=[load(x) for x in [parent,child]]
    files=[x[1] for x in runs]
    metas=[x[2] for x in runs]
    pair=[x[3] for x in runs]
    assert len({m["seed"] for m in metas})==len({m["checkpoint_sha256"] for m in metas})==len({m["behavior_policy_sha256"] for m in metas})==1
    cols=("action_requested_command","action_command","action_body_history","action_behavior_mean","action_depth_history_sha256",
          "action_raw_action","action_applied_target","physics_foot_surface_load","physics_q","physics_dq",
          "physics_torso_pose","physics_applied_torque","physics_foot_pose","depth_processed")
    ticks=dict(action="episode_tick", physics="accepted_tick", depth="exposure_tick")
    lanes=[]
    for sid, (a,b) in enumerate(zip(metas[0]["lanes"], metas[1]["lanes"],strict=True)):
        assert a['slot']==b['slot']==sid and all(a[k]==b[k] for k in ("course","rise_m","going_m","lane_world_y_m"))
        lane=dict(slot=sid,course=b["course"],rise_m=b["rise_m"],going_m=b["going_m"],initial_states_equal=a["initial_state"]==b["initial_state"],
                  outcomes=[x["outcome"] for x in (a,b)], accepted_ticks=[x["accepted_ticks"] for x in (a,b)],
                  policy_steps=[x["policy_steps"] for x in (a,b)],response_start_tick=b["support"]["response_start_tick"])
        for prefix,clock in ticks.items():
            selected=[d[prefix+"_slot"]==sid for d in pair]
            clocks=[d[prefix+"_"+clock][sel] for d,sel in zip(pair,selected)]
            length=min(map(len,clocks))
            assert np.array_equal(clocks[0][:length],clocks[1][:length])
            local={field:[d[field][sel][:length] for d,sel in zip(pair,selected)]
                   for field in cols if field.startswith(prefix+"_")}
            if prefix=="action":
                samples=[act-mu for act,mu in zip(local["action_raw_action"],local["action_behavior_mean"])]
                delta=np.max(np.abs(samples[0]-samples[1]), axis=-1)
                unequal=np.flatnonzero(delta>2e-6)
                lane["action_noise_first_unequal_tick_2e_6"]=int(clocks[0][unequal[0]]) if len(unequal) else None
                lane["initial_raw_sample_max_abs_difference"]=float(np.max(np.abs(samples[0][0]-samples[1][0])))
            for field,(left,right) in local.items():
                neq=(left!=right).reshape(length,-1).any(axis=1); idx=np.flatnonzero(neq)
                lane[field+"_first_unequal_tick"]=int(clocks[0][idx[0]]) if len(idx) else None
        # Independently compare all raw contact points including multi-point order at the first unequal tick.
        sets=[]
        for d in pair:
            s=d["contact_slot"]==sid
            times=d["contact_accepted_tick"][s]
            arr=np.column_stack([d["contact_sensor_id"][s],d["contact_surface_id"][s],d["contact_points"][s]])
            sets.append((times,arr))
        first=None
        first_content=None
        for tick in np.union1d(*[v[0] for v in sets]):
            if tick>min(lane["accepted_ticks"]):
                break
            aa,bb=[v[1][np.searchsorted(v[0],tick,"left"):np.searchsorted(v[0],tick,"right")] for v in sets]
            if np.array_equal(aa,bb):
                continue
            if first is None:
                first=int(tick)
            aa,bb=[v[np.lexsort(v.T[::-1])] for v in (aa,bb)]
            if not np.array_equal(aa,bb):
                first_content=int(tick)
                if aa.shape == bb.shape:
                    lane["point_rows_first_content_max_abs_per_column"]=np.abs(aa-bb).max(axis=0).tolist()
                else:
                    lane["point_rows_first_content_sizes"]=[len(aa),len(bb)]
                break
        lane["contact_points_first_unequal_tick"]=first
        lane["sorted_contact_points_first_unequal_tick"]=first_content
        lanes.append(lane)
    d0,d1=pair
    for clock in sorted(set(d0["action_episode_tick"])|set(d1["action_episode_tick"])):
        slots=[d["action_slot"][d["action_episode_tick"]==clock].tolist() for d in pair]
        if slots[0]!=slots[1]:
            firstdifferent=dict(tick=int(clock),slots_only_in_control=sorted(set(slots[0])-set(slots[1])),
                                slots_only_in_candidate=sorted(set(slots[1])-set(slots[0])))
            break
    else:
        firstdifferent=None
    sums=[sum(l["policy_steps"][j] for l in lanes) for j in (0,1)]
    return dict(trial_seed=metas[0]["seed"],parent_sha256=metas[0]["checkpoint_sha256"],behavior_policy_sha256=metas[0]["behavior_policy_sha256"],
                source_receipts=[str(p) for p in files],receipt_sha256=[p.parent.name for p in files],dataset_sha256=[m["dataset"]["sha256"] for m in metas],
                identical_initial_state_lanes=sum(l["initial_states_equal"] for l in lanes), control_candidate_actions=sums,
                same_returned_outcome=sum(l["outcomes"][0]==l["outcomes"][1] for l in lanes),
                trial_count=75,first_different_active_batch=firstdifferent,
                action_differences=[dict(slot=l["slot"],steps=l["policy_steps"],difference=l["policy_steps"][1]-l["policy_steps"][0],
                                         outcomes=l["outcomes"],response_start_tick=l["response_start_tick"])
                                    for l in lanes if l["policy_steps"][0]!=l["policy_steps"][1]],
                earliest_by_field={field:sorted([[int(t),n] for t,n in Counter(l[field] for l in lanes).items() if t is not None])[:6]
                                   for field in lanes[0] if "unequal_tick" in field},
                identical_common_prefix_count={field:sum(l[field] is None for l in lanes) for field in lanes[0] if "unequal_tick" in field},
                lanes=lanes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("child",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    r=compare(a.parent,a.child)
    a.out.write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print(r["control_candidate_actions"],r["first_different_active_batch"],r["action_differences"])
