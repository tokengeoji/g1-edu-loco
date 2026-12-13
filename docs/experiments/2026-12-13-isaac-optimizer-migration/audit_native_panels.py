# Author: Codex (IIC)
"""Audit the existing periodic 75-lane nominal and v3 panels, using their real checkpoints and raw archives."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from simulation.isaaclab.stair_command import operator_clock_command
from simulation.isaaclab.stair_course import HAZARDS, HEIGHTS_M, KINDS, MAX_SUPPORT_SLIP, SUPPORT_STEPS, TRAIN_GOINGS_M, strict_course_report_valid
from simulation.isaaclab.stair_first_contact import analyze
from simulation.isaaclab.stair_random_command import RandomSpeedSchedule
from simulation.isaaclab.stair_slip import SAFE_GAIT_RULE_ID


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def json_hash(v):
    return sha256(json.dumps(v,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def first_window(eligible):
    if len(eligible)<SUPPORT_STEPS:
        return 0
    windows=np.convolve(eligible.astype(int),np.ones(SUPPORT_STEPS,int),mode="valid")
    ids=np.flatnonzero(windows==SUPPORT_STEPS)
    return int(ids[0]+SUPPORT_STEPS) if len(ids) else 0


def ordered_first_two(lane,ticks,loads):
    """Archive columns are the first and second tread, both feet, then normal and tangential load."""
    assert np.array_equal(ticks,np.arange(1,lane["accepted_ticks"]+1))
    force,speed_force=loads[...,1],loads[...,2]
    ok=(force>=lane["support"]["support_threshold_n"])&(speed_force<=MAX_SUPPORT_SLIP*force)
    if len(ok) and lane["outcome"] in HAZARDS and lane.get("rejected_candidate") is None:
        ok[-1]=False
    first=[first_window(ok[:,foot,0]) for foot in (0,1)]
    second=[first_window(ok[:,foot,1]&(ticks>first[1-foot])) if first[1-foot] else 0 for foot in (0,1)]
    key="descent_support_times_s" if lane["course"]=="down" else "ascent_support_times_s"
    recorded=[[int(round(t/.002)) if t is not None else 0 for t in level] for level in lane["support"][key][:2]]
    assert [first,second]==recorded,(lane["slot"],[first,second],recorded)
    return bool(any(first)),bool(any(second))


def audit(run,update,mode):
    nominal=mode=="nominal"
    directory=run/"fixed-evaluation-metrics/checkpoints" if nominal else run/"training/curriculum-evaluations/random-speed-entry-v3"
    candidates=list(directory.glob(f"{update:08d}-*.json"))
    if not candidates:
        return None
    p,=candidates
    panel=read(p)
    raw=panel["summary" if nominal else "raw"]
    receipt=run/panel["receipt_path"] if nominal else run/"training/partial-traces"/raw["receipt_path"]
    m=read(receipt)
    ck=Path(m["checkpoint_path"])
    binary=receipt.parent/m["dataset"]["path"]
    assert digest(receipt)==receipt.parent.name==raw["receipt_sha256"]
    assert raw["dataset_sha256"]==m["dataset"]["sha256"] and digest(ck)==raw["checkpoint_sha256"]==m["checkpoint_sha256"]
    assert m["behavior_policy_sha256"]==raw["actor_sha256" if nominal else "behavior_policy_sha256"]
    assert m["policy_mode"]=="student_mean" and m["status"]=="recorded" and m["archive_kind"]=="all_started_episodes"
    assert m["seed"]==31001 and m["gait_rule_id"]==SAFE_GAIT_RULE_ID and m["physics_dt_s"]==.002
    if nominal:
        assert raw["ppo_update"]==update and p.name==f'{update:08d}-{raw["receipt_sha256"]}.json'
    else:
        assert p.name==f'{update:08d}-{m["checkpoint_sha256"]}.json' and panel["ppo_updates"]==update
        assert panel["command_experiment"]==dict(mode="random-speed-entry-v3",rollout=0,seed=31001)
    cells=panel["conditions" if nominal else "cells"]
    contacts=analyze(receipt) # Verifies the complete episode dataset checksum before reading raw contacts.
    assert len(cells)==len(contacts)==len(m["lanes"])==75
    assert m["reset_metadata"]["profile"]=="release"
    rows=[]
    with np.load(binary,allow_pickle=False) as z:
        ps,pt=z["physics_slot"],z["physics_accepted_tick"]
        surfaces=[m["surface_names"].index(f"iic_tread_{i}") for i in (1,2)]
        load=z["physics_foot_surface_load"][:,:,surfaces]
        a,t=z["action_slot"],z["action_episode_tick"]
        command=z["action_command"]; request=command if nominal else z["action_requested_command"]
        assert np.array_equal(z["action_raw_action"],z["action_behavior_mean"])
        first=t==0
        assert np.array_equal(a[first],np.arange(75))
        initial_body=z["action_body_history"][first]
        initial_depth=z["action_depth_history_sha256"][first]
        clocks={}
        random=RandomSpeedSchedule(75,31001,0)
        for tick in sorted(set(t.tolist())):
            clocks[tick]=np.asarray(operator_clock_command(tick),np.float32) if nominal else random.requested(tick).copy()
        for i,(lane,cell,contact) in enumerate(zip(m["lanes"],cells,contacts,strict=True)):
            s=lane["support"];conf=lane["course_geometry"]
            assert i==lane["slot"]==cell["slot"]==contact["slot"] and cell["outcome"]==lane["outcome"]
            assert not contact["collision_on_first_stair_contact"] or contact["first_stair_contact_observed"]
            for k,v in contact.items():
                assert cell[k]==v,(k,cell[k],v)
            assert conf["command_protocol"]==("operator-clock-v1" if nominal else "random-speed-entry-v3")
            assert conf["finish_hold_s"]==1 and conf["geometry"]["width_m"]==1.30 and conf["geometry"]["step_count"]==4
            if nominal: assert not conf.get("command_experiment")
            else: assert conf["command_experiment"]==panel["command_experiment"]
            times=t[a==i]
            assert np.array_equal(times,np.arange(len(times))*10)
            expected=np.stack([clocks[tick] if nominal else clocks[tick][i] for tick in times])
            assert np.array_equal(request[a==i],expected)
            first_ok,second_ok=ordered_first_two(lane,pt[ps==i],load[ps==i])
            clear=not contact["first_stair_contact_later_treads_only"]
            safe=strict_course_report_valid(s,expected_rule_id=SAFE_GAIT_RULE_ID)
            assert safe==lane["success"]==(lane["outcome"]=="complete")
            if safe:
                assert s["stopped_s"]>=1.0 and s["slip_violation"] is None
                assert lane["course"]=="down" or s["ascent_levels"]==4
                assert lane["course"]=="up" or s["descent_levels"]==4
                assert lane["course"]!="continuous" or s["upper_crossed_s"] is not None
            if not nominal: assert cell["first_stable"]==bool(clear and first_ok)
            rows.append(dict(slot=i,course=lane["course"],rise_m=lane["rise_m"],going_m=lane["going_m"],
                reached=contact["first_stair_contact_observed"],collision=contact["collision_on_first_stair_contact"],
                stable_first=int(clear and first_ok),stable_second=int(clear and second_ok),
                four_up=int(s["ascent_levels"]==4),safe=int(safe),terminal=lane["outcome"],reward=lane["reward"],
                signatures=dict(reset_state=json_hash(lane["initial_state"]),body=sha256(initial_body[i].tobytes()).hexdigest(),
                    depth=initial_depth[i].tobytes().hex(),geometry=json_hash(conf["geometry"]),full_course=json_hash(conf))))
    assert {(r["course"],r["rise_m"],r["going_m"]) for r in rows}=={(k,h,d) for k in KINDS for h in HEIGHTS_M for d in TRAIN_GOINGS_M}
    ckstate=torch.load(ck,map_location="cpu",weights_only=True)
    groups=ckstate["optimizer"]["param_groups"];progress=ckstate["progress"]
    assert progress["ppo_updates"]==update
    provenance=dict(checkpoint=str(ck), checkpoint_sha256=m["checkpoint_sha256"], actor_sha256=m["behavior_policy_sha256"],
        dataset=str(binary),dataset_sha256=m["dataset"]["sha256"],receipt=str(receipt),receipt_sha256=digest(receipt),
        native_panel=str(p),native_panel_sha256=digest(p),seed=m["seed"],ppo_update=update,
        optimizer_schedule=groups[0].get("schedule","legacy-single-Adam"),optimizer_lrs=[g["lr"] for g in groups],
        training_transitions=progress["transitions"],training_optimizer_steps=progress["optimizer_steps"],
        optimizer_parent_update=progress.get("optimizer_parent_update"),optimizer_parent_sha256=progress.get("optimizer_parent_sha256"),
        gait_rule_id=SAFE_GAIT_RULE_ID,slip_rule_id=m["lanes"][0]["support"]["slip_rule_id"],request_protocol=conf["command_protocol"])
    summary=counts(rows)
    assert summary["all"]["safe"]==(raw["safe_complete"] if nominal else panel["safe_completions"])
    return dict(provenance=provenance,rows=rows,by_course=summary)


def counts(rows):
    summary={}
    for kind in ("all","up","down","continuous"):
        g=[r for r in rows if kind in ("all",r["course"])]
        terminals=Counter(x["terminal"] for x in g)
        summary[kind]=dict(attempts=len(g),**{k:sum(r[k] for r in g) for k in ("reached","collision","stable_first","stable_second","safe")},
            mean_episode_reward=float(np.mean([r["reward"] for r in g])), terminal_counts=dict(sorted(terminals.items())))
    return summary


def compare(old,new):
    a,b=old["rows"],new["rows"]
    pairs=list(zip(a,b,strict=True))
    assert all(all(x[k]==y[k] for k in ("slot","course","rise_m","going_m")) for x,y in pairs)
    matches={k:sum(x["signatures"][k]==y["signatures"][k] for x,y in pairs) for k in a[0]["signatures"]}
    focus=[{k:r[k] for k in ("slot","stable_first","stable_second","four_up","safe","terminal")} for r in a+b
           if (r["course"],r["rise_m"],r["going_m"])==("up",.05,.26)]
    successes={arm:[r["slot"] for r in rows if r["safe"]] for arm,rows in [("before",a),("after",b)]}
    return dict(before=old["provenance"],after=new["provenance"],initial_matches=matches,
               by_course_before=old["by_course"],by_course_after=new["by_course"],safe_slots=successes,
               up_5cm_26cm=dict(before=focus[0],after=focus[1]),changed_terminals=sum(x["terminal"]!=y["terminal"] for x,y in pairs))


def write(path,row):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--before",type=int,required=True)
    p.add_argument("--after",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    modes=["nominal","v3"]
    baseline={m:audit(args.run,args.before,m) for m in modes}
    assert all(baseline.values())
    result=dict(run=args.run.name,before=args.before,after=args.after,
        scope="Ordinary scheduled frozen-model evaluations, one trial per geometry/route and one fixed seed. Checkpoints are trained on sequential native rollouts with different inputs. These before/after counts do not isolate the optimizer from other training effects.",
        metrics="Raw first stair contact includes platform lip. Stable first and second use successive ordered 40 ms load/speed support on alternate feet starting with the first tread and exclude later-tread-only initial contact. On continuous courses these are the initial ascending treads.",
        phases={}, latest_status="awaiting_native_receipts")
    for mode in modes:
        base=baseline[mode]
        result["phases"][mode]=dict(before=base["provenance"],by_course_before=base["by_course"])
    write(args.output,result)
    while True:
        for mode in modes:
            if "after" in result["phases"][mode]:continue
            after=audit(args.run,args.after,mode)
            if after:
                result["phases"][mode]=compare(baseline[mode],after)
                print(mode,result["phases"][mode]["by_course_after"]["all"],flush=True)
                write(args.output,result)
        if all("after" in item for item in result["phases"].values()):
            result["latest_status"]="verified"
            write(args.output,result)
            break
        time.sleep(15)
