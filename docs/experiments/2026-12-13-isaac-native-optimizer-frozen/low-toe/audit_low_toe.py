"""Forensic CPU replay of the loaded state of the latched foot at each 'low_toe_at_lip' decision."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

FEET=("left","right")

def sha(path):
    with path.open("rb") as source:
        return file_digest(source,"sha256").hexdigest()

def blocks(mask):
    where=np.flatnonzero(mask)
    return [] if not len(where) else np.split(where,np.flatnonzero(np.diff(where)!=1)+1)

def foot_cycles(ticks,loads,pose,threshold):
    cycles=[]
    for foot in (0,1):
        force=loads[:,foot]
        positive=force[:,:,0].sum(axis=1)>0
        qualified=((force[:,:,1]>=threshold)&(force[:,:,2]<=.2*force[:,:,1])).any(axis=1)
        # Bounds are descriptive criteria for re-stepping on the archived 2 ms timeline.
        for run in blocks(~positive):
            if len(run)<20: continue
            start,beyond=int(run[0]),int(run[-1])+1
            if start<1 or beyond>=len(ticks): continue
            prior=qualified[max(0,start-50):start]
            next_=qualified[beyond:beyond+50]
            if not any(len(a)>=20 for a in blocks(prior)) or not any(len(a)>=20 for a in blocks(next_)): continue
            origin=pose[start-1,foot,:3]; landing=pose[beyond,foot,:3]
            peak=float(pose[start:beyond,foot,2].max()-origin[2])
            forward=float(landing[0]-origin[0]);dxdy=float(np.linalg.norm(landing[:2]-origin[:2]))
            cycles.append(dict(foot=FEET[foot],first_free_tick=int(ticks[start]),recontact_tick=int(ticks[beyond]),
                airborne_s=.002*len(run),ankle_x_change_mm=1000*forward,horizontal_change_mm=1000*dxdy,
                peak_ankle_lift_mm=1000*peak,forward_step=bool(peak>=.01 and forward>=.02)))
    return sorted(cycles,key=lambda x:x["first_free_tick"])

def audit(path):
    manifest=json.loads(path.read_bytes()); assert sha(path)==path.parent.name
    dataset=path.parent/manifest["dataset"]["path"]
    assert sha(dataset)==manifest["dataset"]["sha256"]
    assert manifest["policy_mode"]=="student_mean" and manifest["gait_rule_id"]=="impact-free-balanced-route-slip-material-v4"
    assert manifest["foot_surface_load_features"]==["normal_n","top_normal_n","top_normal_times_slip_n_m_s"]
    assert manifest["terrain_sensor_links"][:2]==["left_ankle_roll_link","right_ankle_roll_link"]
    with np.load(dataset,allow_pickle=False) as z:
        names=("action_slot action_episode_tick action_entry_reason action_entry_phase action_command action_requested_command "
               "action_entry_swing_foot physics_slot physics_accepted_tick physics_foot_pose physics_torso_pose physics_foot_surface_load "
               "contact_slot contact_accepted_tick contact_sensor_id contact_surface_id contact_points")
        d={k:z[k] for k in names.split()}
    lanes=[]; totals=Counter(); dead=Counter()
    for slot,lane in enumerate(manifest["lanes"]):
        acts=d["action_slot"]==slot
        ticks=d["action_episode_tick"][acts]; reasons=d["action_entry_reason"][acts]
        hold=reasons==b"low_toe_at_lip"; is_dead=lane["outcome"]=="deadline"
        if not hold.any() and not is_dead: continue
        feet=d["action_entry_swing_foot"][acts]; raw_req=d["action_requested_command"][acts]
        out=d["action_command"][acts]
        assert np.array_equal(ticks,np.arange(len(ticks))*10)
        assert np.all(np.isin(feet[hold],[0,1])) and (raw_req[hold,0]>0).all() and (out[hold,0]==0).all()
        phys=d["physics_slot"]==slot
        phys_ticks=d["physics_accepted_tick"][phys]
        assert np.array_equal(phys_ticks,np.arange(1,lane["accepted_ticks"]+1))
        load=d["physics_foot_surface_load"][phys]; pos=d["physics_foot_pose"][phys]; torso=d["physics_torso_pose"][phys]
        # Verify the stored force sums independently using the raw link/surface/contact normal.
        cp=(d["contact_slot"]==slot)&(d["contact_sensor_id"]<2)
        ct=d["contact_accepted_tick"][cp]-1; links=d["contact_sensor_id"][cp]; surfaces=d["contact_surface_id"][cp]
        pts=d["contact_points"][cp]; summed=np.zeros_like(load[:,:,:,:2])
        np.add.at(summed[...,0],(ct,links,surfaces),pts[:,0])
        top=pts[:,6]>=lane["course_geometry"]["foot_top_min_normal_z"]
        np.add.at(summed[...,1],(ct[top],links[top],surfaces[top]),pts[top,0])
        np.testing.assert_allclose(summed,load[:,:,:,:2],atol=1e-8,rtol=1e-10)
        threshold=lane["support"]["support_threshold_n"]; total=Counter()
        total["lanes"]=1; total["decisions"]=int(hold.sum())
        def bits(a):
            t=int(ticks[a]);foot=int(feet[a]); windows=load[t-20:t]
            f=windows[-1].sum(axis=1); selected=f[foot]; opposite=f[1-foot]
            sustained=((windows[...,1]>=threshold)&(windows[...,2]<=.2*windows[...,1])).all(axis=0).any(axis=1)
            return dict(selected_loaded=int(selected[1]>=threshold),selected_lighter_contact=int(selected[1]<threshold and selected[0]>0),
                selected_no_positive_contact=int(selected[0]==0),selected_stable_top_prior_40ms=int(sustained[foot]),
                selected_contact_free_prior_40ms=int(np.all(windows[:,foot,:,0]==0)),
                opposite_loaded=int(opposite[1]>=threshold),opposite_stable_top_prior_40ms=int(sustained[1-foot]),
                selected_loaded_opposite_unloaded=int(selected[1]>=threshold and opposite[1]<threshold),
                bilateral_loaded=int(np.all(f[:,1]>=threshold)))
        selected_surfaces=Counter()
        selected_sides=Counter()
        for a in np.flatnonzero(hold):
            total.update(bits(a))
            t=int(ticks[a]); foot=int(feet[a]); top_by_surface=load[t-1,foot,:,1]
            selected_sides[FEET[foot]]+=1
            if top_by_surface.sum()>=threshold:
                selected_surfaces[manifest["surface_names"][int(np.argmax(top_by_surface))]]+=1
        segments=[]
        for b in blocks(hold):
            for group in np.split(b,np.flatnonzero(np.diff(feet[b])!=0)+1):
                t0,t1=int(ticks[group[0]]),min(int(ticks[group[-1]])+10,lane["accepted_ticks"])
                segment=pos[t0-1:t1,:,:3]; body=torso[t0-1:t1,:3]
                sums=Counter()
                for a in group:sums.update(bits(a))
                segments.append(dict(first_tick=t0,end_tick=t1,decisions=len(group),s=(t1-t0)*.002,
                    selected=FEET[feet[group[0]]],state_counts=dict(sums),
                    ankle_link_span_xyz_mm=(1000*np.ptp(segment.astype(float),axis=0)).tolist(),
                    root_span_xyz_mm=(1000*np.ptp(body.astype(float),axis=0)).tolist(),
                    selected_top_load_median_n=float(np.median(load[t0-1:t1,feet[group[0]],:,1].sum(axis=1)))))
        longest=max(segments,key=lambda r:r["decisions"]) if segments else None
        first=segments[0]["first_tick"] if segments else None
        cycles=foot_cycles(phys_ticks,load,pos,threshold) if is_dead else []
        for cycle in cycles:
            air_interval=(ticks>=cycle["first_free_tick"])&(ticks<cycle["recontact_tick"])
            overlap=hold&air_interval
            cycle.update(
                decisions_during_airborne=int(air_interval.sum()),low_toe_decisions_during_airborne=int(overlap.sum()),
                designated_other_foot_during_lows=int(np.sum(FEET.index(cycle["foot"])!=feet[overlap])))
        qualified=[c for c in cycles if c["forward_step"] and first is not None and c["first_free_tick"]>=first]
        if longest:
            lo,hi=longest["first_tick"],longest["end_tick"]
            longest["stepping_cycles"]= [c for c in cycles if lo<=c["first_free_tick"] and c["recontact_tick"]<=hi]
            total["lanes_with_hold"]=1
        totals.update(total)
        if is_dead: dead.update(total)
        lanes.append(dict(slot=slot,course=lane["course"],rise_m=lane["rise_m"],going_m=lane["going_m"],outcome=lane["outcome"],
            threshold_n=threshold,counts=dict(total),first_hold_tick=first,longest_hold=longest,
            hold_segments=len(segments),selected_sides=selected_sides,dominant_loaded_surface=selected_surfaces,first_ordered_support=bool(lane["support"]["ascent_levels"]+lane["support"]["descent_levels"]),
            forward_steps_after_first_hold=qualified,all_supported_contact_free_cycles=cycles if is_dead else None,
            hold_duration_s_by_foot={foot:sum(s["s"] for s in segments if s["selected"]==foot) for foot in FEET}))
    return dict(receipt=str(path),receipt_sha256=sha(path),dataset_sha256=sha(dataset),seed=manifest["seed"],
         checkpoint_sha256=manifest["checkpoint_sha256"],legs=FEET,all_started_lanes=len(manifest["lanes"]),
         all_lanes_with_holds=totals,deadline_lanes=dead,deadline_or_had_hold=lanes,
         criteria={"single_tick_loaded":"sum of top normals on the designated foot at the accepted 2 ms tick >= recorded threshold",
         "single_tick_unloaded":"sum of all foot contact normals is zero; no-contact witness only, not a clearance measurement",
         "sustained_support":"same surface qualified with >=10% body weight and load-weighted tangential speed <=0.20 m/s on all 20 previous 2 ms ticks through decision",
         "swing_episode":"at least 40ms of zero positive foot normal, successive 40ms supported within 100ms on each side; no direct actor input",
         "forward_step":"swing episode, at least 10mm upward ankle motion and 20mm forward ankle motion on recontact",
         "link_span":"per-foot world ankle-roll-link coordinate ranges during each longest hold, not integrated sole-slip distance"})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("receipt",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(audit(a.receipt),indent=2,allow_nan=False)+"\n")
