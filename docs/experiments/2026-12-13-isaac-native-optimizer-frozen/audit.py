"""Rebuild frozen G1 mean actions, strict totals, and cross-model start identity from immutable archives."""
import argparse
from collections import Counter
from hashlib import sha256, file_digest
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from simulation.isaaclab.stair_episode_archive import restore_depth_history
from simulation.isaaclab.stair_first_contact import analyze
from simulation.isaaclab.stair_contact_progress import add_ordered_support
from simulation.isaaclab.stair_random_command import RandomSpeedSchedule
from simulation.isaaclab.stair_slip import MATERIAL_GAIT_RULE_ID, slip_report_valid
from simulation.isaaclab.stair_vector_trace import _policy_sha
from simulation.policy.training_prep.stair_network import StairMeanPolicy

COURSES=("up","down","continuous")
ARMS=("parent311","adaptive315","legacy315")
COUNTS=("reached","first_collision","first_stable","ordered_first_support_clear","second_stable","four_levels","safe")

def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()

def row_sha(value):
    return sha256(value.tobytes(order="C")).hexdigest()

def counts(rows):
    return dict(trials=len(rows),**{k:sum(r[k] for r in rows) for k in COUNTS},
                outcomes=dict(Counter(r["outcome"] for r in rows)))

def load_arm(path, expected_mode="random-speed-entry-v3"):
    receipt=json.loads(path.read_bytes())
    assert path.parent.name==digest(path)
    dataset=path.parent / receipt["dataset"]["path"]
    assert digest(dataset)==receipt["dataset"]["sha256"]
    chk=Path(receipt["checkpoint_path"])
    assert digest(chk)==receipt["checkpoint_sha256"]
    model=StairMeanPolicy()
    payload=torch.load(chk,map_location="cpu",weights_only=True)
    model.load_state_dict(payload["mean_policy"],strict=True)
    model.eval()
    assert _policy_sha(model,None)==receipt["behavior_policy_sha256"]
    assert receipt["gait_rule_id"]==MATERIAL_GAIT_RULE_ID and receipt["policy_mode"]=="student_mean"
    assert receipt["reset_metadata"]["profile"]=="release" and receipt["physics_dt_s"]==.002
    hits=analyze(path)
    rows=[]; inputs=[]; initial_actions=[]; max_err=0.; act_count=0
    with np.load(dataset,allow_pickle=False) as ex:
        cols=("action_slot action_episode_tick action_command action_requested_command action_body_history action_raw_action "
              "action_depth_history_frame_ids action_depth_history_frame_ticks action_depth_history_sha256 action_behavior_mean "
              "depth_slot depth_exposure_tick depth_frame_id depth_processed")
        data={k:ex[k] for k in cols.split()}
        raw_first={}
        for k in ("depth_raw_axial_m","depth_left_axial_m","depth_right_axial_m"):
            first=data["depth_exposure_tick"]==0
            slots=data["depth_slot"][first]
            raw_first[k]=[row_sha(v) for v in ex[k][first][slots.argsort()]]
    schedule=RandomSpeedSchedule(75,receipt["seed"],0)
    nominal={int(t):schedule.requested(t) for t in np.unique(data["action_episode_tick"])}
    for lane,hit in zip(receipt["lanes"],hits,strict=True):
        slot=lane["slot"]; support=lane["support"]; outcome=lane["outcome"]
        spec=lane["course_geometry"]
        assert spec["command_experiment"]==dict(mode=expected_mode,seed=receipt["seed"],rollout=0)
        np.testing.assert_array_equal(spec["speed_targets_m_s"],schedule.targets[slot])
        assert lane["gait_rule_id"]==MATERIAL_GAIT_RULE_ID and support["slip_checked_ticks"]==lane["accepted_ticks"]
        assert spec["finish_hold_s"]==1. and (outcome=="complete")==lane["success"]
        if lane["success"]:
            assert slip_report_valid(support,lane["accepted_ticks"]) and support["bilateral_stop_contact_s"]>=1.
            assert not support["slip_violation"] and support["forbidden_contact"] is None and support["stopped_s"]>=1.
            assert not support["route_exit_observed"] and not support["gait_violation"]
            assert (lane["course"]=="up" or support["descent_levels"]==4)
            assert (lane["course"]=="down" or support["ascent_levels"]==4)
            assert (lane["course"]!="continuous" or support["upper_crossed_s"] is not None)
        mask=data["action_slot"]==slot
        frames=data["depth_slot"]==slot
        tick=data["action_episode_tick"][mask]
        assert np.array_equal(tick,np.arange(len(tick))*10)
        wanted=data["action_requested_command"][mask]
        np.testing.assert_array_equal(wanted,[nominal[int(t)][slot] for t in tick])
        body=data["action_body_history"][mask]
        raw=data["action_raw_action"][mask]; recorded=data["action_behavior_mean"][mask]
        np.testing.assert_array_equal(raw,recorded)
        assert raw.shape==(len(tick),29)
        hist=restore_depth_history({
            "episode_tick":tick,
            **{k:data["action_"+k][mask] for k in ("depth_history_frame_ids","depth_history_frame_ticks","depth_history_sha256")}},
            {k:data[k][frames] for k in ("depth_frame_id","depth_exposure_tick","depth_processed")})
        with torch.inference_mode():
            predicted=model(torch.from_numpy(body),torch.from_numpy(hist)).numpy()
        err=float(np.max(np.abs(predicted-raw)))
        assert np.isfinite(err) and err<1.e-4, f"CPU-vs-recorded mean error {err} on {slot}"
        max_err=max(max_err,err)
        act_count+=len(raw)
        levels=support["descent_levels"] if lane["course"]=="down" else support["ascent_levels"]
        contact=support["forbidden_contact"]
        first_surface=bool(contact and (contact["surface"]=="iic_tread_1" or (
            lane["course"]=="down" and contact["surface"]=="iic_upper_approach"
            and abs(contact["point_w"][0]-spec["geometry"]["start_x_m"])<=.02)))
        watcher=add_ordered_support(lane,{"first_surface_or_lip_collision":int(first_surface)},hit)
        rows.append(dict(slot=slot,course=lane["course"],rise_m=lane["rise_m"],going_m=lane["going_m"],outcome=outcome,
            reached=hit["first_stair_contact_observed"],first_collision=hit["collision_on_first_stair_contact"],
            first_stable=int(levels>=1 and not hit["first_stair_contact_later_treads_only"]),
            ordered_first_support_clear=watcher["ordered_first_support_clear"],
            terminal_first_tread_or_departure_lip=first_surface,second_stable=int(levels>=2),four_levels=int(levels>=4),safe=int(lane["success"]),
            ascent_levels=support["ascent_levels"],descent_levels=support["descent_levels"],
            first_contact_tick=hit["first_stair_contact_tick"],stop_s=support["stopped_s"]))
        inputs.append(dict(slot=slot,
            state=lane["initial_state"],
            geometry_and_speed_plan=spec,
            history_ids=row_sha(data["action_depth_history_frame_ids"][mask][0]),
            history_ticks=row_sha(data["action_depth_history_frame_ticks"][mask][0]),
            body=row_sha(body[0]),depth_history=row_sha(hist[0]),
            operator_cmd=row_sha(wanted[0]),effective_cmd=row_sha(data["action_command"][mask][0]),
            **{k:v[slot] for k,v in raw_first.items()}))
        initial_actions.append(raw[0])
    assert len(rows)==75 and len({(r["course"],r["rise_m"],r["going_m"]) for r in rows})==75
    report=dict(seed=receipt["seed"],update=payload["progress"]["ppo_updates"],checkpoint_sha256=receipt["checkpoint_sha256"],
        receipt=str(path),receipt_sha256=digest(path),dataset_sha256=receipt["dataset"]["sha256"],
        behavior_policy_sha256=receipt["behavior_policy_sha256"],rows=rows,overall=counts(rows),
        by_course={c:counts([r for r in rows if r["course"]==c]) for c in COURSES},
        recomputed_cpu_actions=act_count,max_abs_cpu_vs_gpu_action_error=max_err,examined_joint_commands=29*act_count,
        same_recorded_mean_and_action=True,
        source_checkpoint=str(chk),reset=receipt["reset_metadata"])
    return report,inputs,np.stack(initial_actions)

def paired(arms,a,b):
    ra,ia,aa=arms[a]; rb,ib,ab=arms[b]
    assert ra["seed"]==rb["seed"] and ra["reset"]==rb["reset"]
    same={k:sum(x[k]==y[k] for x,y in zip(ia,ib,strict=True)) for k in ia[0] if k!="slot"}
    assert all(count==75 for count in same.values()), same
    assert [x["slot"] for x in ia]==[x["slot"] for x in ib]==list(range(75))
    delta=np.abs(ab-aa)
    by_joint=(delta>0).sum(axis=0)
    switches={key:dict(Counter(f'{x[key]} -> {y[key]}' for x,y in zip(ra["rows"],rb["rows"],strict=True)))
              for key in (*COUNTS,"outcome")}
    return dict(arms=[a,b],seed=ra["seed"],trials=75,identical_initial_lanes=same,
        initial_actions_different_lanes=int(np.any(delta!=0,axis=1).sum()),
        initial_changed_lanes_per_joint_29=by_joint.tolist(),max_abs_initial_action_delta=float(delta.max()),
        mean_abs_initial_action_delta=float(delta.mean()), paired_outcomes=switches)

def weight_changes(root,a,b):
    payload=[torch.load(json.loads((root/"pins"/(n+".json")).read_text())["path"],map_location="cpu",weights_only=True)
             for n in (a,b)]
    out={}
    for part in ("actor","encoder"):
        w0,w1=[p["mean_policy"] for p in payload]; keys=[k for k in sorted(w0) if k.startswith(part+".")]
        differences=torch.cat([(w1[k].double()-w0[k].double()).flatten() for k in keys])
        out[part]=dict(tensors=len(keys),elements=len(differences),changed=int(differences.count_nonzero()),
             l2_norm=float(differences.norm()),max_abs=float(differences.abs().max()))
    return dict(arms=[a,b],modules=out)

def report(root):
    protocol=json.loads((root/"protocol.json").read_text())
    aggregate={n:[] for n in ARMS}
    panels=[]; comparison=[]
    for seed in (protocol["primary_seed"],protocol["second_seed"]):
        arms={}
        for arm in ARMS:
            folder=root/str(seed)/arm
            if not (folder/"score.json").exists(): continue
            path=Path((folder/"receipt-path.txt").read_text().strip())
            r,inputs,actions=load_arm(path)
            assert r["seed"]==seed and r["update"]==(311 if arm=="parent311" else 315)
            assert r["checkpoint_sha256"]==json.loads((root/"pins"/(arm+".json")).read_text())["sha256"]
            r["camera_provenance"]=json.loads((folder.parent/"reset"/(arm+"-reset.json")).read_text())
            for k in ("native","canonical"):
                assert digest(Path(r["camera_provenance"][k+"_path"]))==r["camera_provenance"][k+"_sha256"]
            r["arm"]=arm
            aggregate[arm].extend(r["rows"])
            arms[arm]=(r,inputs,actions)
            panels.append(r)
        for a,b in itertools.combinations(arms,2):
            comparison.append(paired(arms,a,b))
    count_summary={a:dict(overall=counts(rows),by_course={c:counts([r for r in rows if r["course"]==c]) for c in COURSES})
                   for a,rows in aggregate.items()}
    changes=[weight_changes(root,a,b) for a,b in itertools.combinations(ARMS,2) if all((root/"pins"/(n+".json")).is_file() for n in (a,b))]
    return dict(metric_definitions={
        "first_stable":"ordered first-tread support achieved before terminal, first encounter not solely on later treads; allows subsequent first-tread/departure-lip collision",
        "ordered_first_support_clear":"canonical add_ordered_support: reached and ordered support, no terminal first-tread or descent departure-lip collision, no first-encounter collision or later-only first encounter",
    },protocol=protocol,status="complete" if len(panels)==6 else "partial",panels=panels,paired_preconditions=comparison,
                weights=changes,aggregate=count_summary)
if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--dry-receipt",type=Path)
    args=p.parse_args()
    if args.dry_receipt:
        item=load_arm(args.dry_receipt)[0]
        print(item["overall"],item["recomputed_cpu_actions"],item["max_abs_cpu_vs_gpu_action_error"])
    else:
        result=report(args.root)
        out=args.root/"matched-audit.json"
        temp=out.with_suffix(".tmp")
        temp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        temp.replace(out)
        print(result["status"],result["aggregate"])
