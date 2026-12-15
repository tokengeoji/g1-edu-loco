"""Rebuild every v3 and candidate command on a single unchanged native 311 trajectory."""
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import sys
import numpy as np
from simulation.isaaclab.stair_entry_bilateral_guard import BilateralToeGuard
from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness
from simulation.isaaclab.stair_entry_optical_replay import relative_feet
from simulation.isaaclab.stair_policy import load_config
from simulation.isaaclab.stair_entry_readiness import _rotate
from simulation.isaaclab.stair_entry_swing_foot import _POINTS,_RADIUS

def digest(path):
    with path.open("rb") as stream:return file_digest(stream,"sha256").hexdigest()

def run(path):
    meta=json.loads(path.read_bytes()); assert digest(path)==path.parent.name
    archive=path.parent/meta["dataset"]["path"]
    assert digest(archive)==meta["dataset"]["sha256"]
    recorded_mode=meta["lanes"][0]["course_geometry"]["command_experiment"]["mode"]
    assert recorded_mode in ("random-speed-entry-v3","v3-bilateral-toe-owner-eval")
    cfg=load_config(Path("/workspace/stair-model"))["scene"]["camera"]
    fields=("action_slot action_episode_tick action_observed_gravity action_observed_angular action_requested_command action_entry_swing_foot "
            "action_entry_reason action_command action_entry_phase physics_slot physics_accepted_tick physics_torso_pose physics_foot_pose "
            "physics_foot_surface_load depth_slot depth_exposure_tick depth_raw_axial_m")
    with np.load(archive,allow_pickle=False) as z:
        d={k:z[k] for k in fields.split()}
        if recorded_mode=="v3-bilateral-toe-owner-eval":
            d.update({k:z[k] for k in ("action_source_toe_guard","action_bilateral_guard_owner")})
    totals=Counter();lanes=[];samples=[];metric=lambda a,b: np.max(np.abs(a-b)) if a.size else 0.
    for slot,lane in enumerate(meta["lanes"]):
        a,b=OrdinalStairEntryReadiness(1,cfg),BilateralToeGuard(1,cfg)
        phys=d["physics_slot"]==slot; ticks=d["physics_accepted_tick"][phys]
        assert np.array_equal(ticks,np.arange(1,lane["accepted_ticks"]+1))
        feet=np.concatenate(([lane["initial_state"]["foot_pose"]],d["physics_foot_pose"][phys]))
        torso=np.concatenate(([lane["initial_state"]["torso_pose"]],d["physics_torso_pose"][phys]))
        forces=d["physics_foot_surface_load"][phys]
        actions=np.flatnonzero(d["action_slot"]==slot); image=np.flatnonzero(d["depth_slot"]==slot); cursor=0
        counts=Counter(); first=None;max_error=0
        for j in actions:
            t=int(d["action_episode_tick"][j])
            while cursor<len(image) and d["depth_exposure_tick"][image[cursor]]<=t:
                frame=image[cursor];e=int(d["depth_exposure_tick"][frame]);cursor+=1
                fk=relative_feet(torso[e],feet[e])[None]
                for gate in (a,b):gate.capture(e,d["depth_raw_axial_m"][frame:frame+1],torso[e:e+1,3:],fk)
            request=d["action_requested_command"][j:j+1];grav=d["action_observed_gravity"][j:j+1]
            angular=d["action_observed_angular"][j:j+1];fk=relative_feet(torso[t],feet[t])[None]
            before=a.command(t,request,grav,angular,fk)[0]
            after=b.command(t,request,grav,angular,fk)[0]
            recorded_gate,recorded_cmd=(b,after) if recorded_mode=="v3-bilateral-toe-owner-eval" else (a,before)
            e=metric(recorded_cmd,d["action_command"][j]);max_error=max(e,max_error)
            assert e<2e-6 and recorded_gate.last[0]["reason"]==d["action_entry_reason"][j].decode() and recorded_gate.phase[0]==d["action_entry_phase"][j].decode()
            if recorded_mode=="v3-bilateral-toe-owner-eval":
                assert b.last[0]["source_toe_guard"]==d["action_source_toe_guard"][j]
                assert b.last[0]["bilateral_guard_owner"]==d["action_bilateral_guard_owner"][j]
            assert a.phase[0]==b.phase[0] and a.swing[0]==b.swing[0]
            counts["decisions"]+=1
            if a.last[0]["reason"]=="low_toe_at_lip":counts["v3_low_holds"]+=1
            if metric(before,after)<2e-6:continue
            assert a.last[0]["reason"]=="low_toe_at_lip" and b.last[0]["reason"]=="observed_bilateral_swing_behind_lip"
            assert before[0]==0. and after[0]==request[0,0] and np.array_equal(before[1:],after[1:])
            assert lane["course"]!="down"
            source=a.swing[0];swing=b.last[0]["bilateral_guard_owner"];assert source==1-swing
            win=forces[t-20:t]
            force=forces[t-1].sum(axis=1);thr=lane["support"]["support_threshold_n"]
            geom=lane["course_geometry"]["geometry"];lip=geom["start_x_m"];top=geom["riser_height_m"]+lane["course_geometry"]["spawn_floor_z_m"]
            points=feet[t,:,None,:3]+_rotate(feet[t,:,None,3:],_POINTS)
            true_lead=np.max(points[:,:,0]+_RADIUS,axis=1)-lip
            toe_clearance=(points[:,4,2]-_RADIUS[4])-top
            old_air=bool(force[source,0]==0)
            next_tick=min(t+10,lane["accepted_ticks"])
            pose=feet[t:next_tick+1]
            samples_w=pose[:,:,None,:3]+_rotate(pose[:,:,None,3:],_POINTS)
            offsets=samples_w[:,:,:,0]+_RADIUS-lip
            clearance=samples_w[:,:,:,2]-_RADIUS-top
            airborne=forces[t-1:next_tick,:,:,0].sum(axis=2)==0
            low_air=airborne&np.any((offsets>-.085)&(offsets<.012)&(clearance<.013),axis=2)
            swing_low=bool(low_air[0,swing])
            old_low=bool(low_air[0,source])
            interval_low=bool(np.any(low_air))
            unsafe=bool(old_air or swing_low or true_lead.max()>=0 or force[source,1]<thr)
            counts.update(changed=1,original_designation_airborne=int(old_air),original_true_airborne_low_toe=int(old_low),
                          new_true_airborne_low_toe=int(swing_low),released_with_either_true_toe_at_or_over_lip=int(true_lead.max()>=0),
                          prior_owner_loaded=int(force[source,1]>=thr),new_owner_contact_free=int(force[swing,0]==0),
                          new_owner_loaded=int(force[swing,1]>=thr),unsafe_witness=int(unsafe),
                          low_airborne_within_issued_interval=int(interval_low))
            record=dict(slot=slot,tick=t,old_foot=source,new_foot=swing,original_normal_n=force[source,0],original_top_n=force[source,1],
                opposite_normal_n=force[swing,0],true_toe_longitudinal_offset_m=true_lead.tolist(),
                true_front_sphere_clearance_above_first_top_m=toe_clearance.tolist(),unsafe_witness=unsafe,
                issued_interval_final_tick=next_tick,low_airborne_within_issued_interval=interval_low,
                original_stable_top_40ms=bool(np.any(((win[:,source,:,1]>=thr)&(win[:,source,:,2]<=.2*win[:,source,:,1])).all(axis=0))),
                original_reason=a.last[0]["reason"],candidate_reason=b.last[0]["reason"],baseline_cmd=before.tolist(),candidate_cmd=after.tolist())
            samples.append(record)
            if first is None:first=t
        totals.update(counts)
        lanes.append(dict(slot=slot,course=lane["course"],height_m=lane["rise_m"],going_m=lane["going_m"],outcome=lane["outcome"],
                         first_changed_tick=first,counts=counts,max_replay_error=float(max_error)))
    return dict(receipt=str(path),receipt_sha256=digest(path),dataset_sha256=meta["dataset"]["sha256"],
                checkpoint_sha256=meta["checkpoint_sha256"],seed=meta["seed"],counts=totals,changed=samples,lanes=lanes)
if __name__=="__main__":
    src,dest=map(Path,sys.argv[1:]);dest.write_text(json.dumps(run(src),indent=2,allow_nan=False)+"\n")
