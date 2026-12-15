"""Check two command edits against the same optical and local-kinematic observations as the v5 gate."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_entry_optical_replay import relative_feet
from simulation.isaaclab.stair_entry_readiness import _level_basis, _rotate
from simulation.isaaclab.stair_entry_readiness_v4 import WaypointEntryReadiness
from simulation.isaaclab.stair_entry_swing_foot import _POINTS, _RADIUS
from simulation.isaaclab.stair_policy import load_config
from score_first_tread import digest


def local_marks(feet, gravity):
    return (feet[:,None,:3] + _rotate(feet[:,None,3:], _POINTS)) @ _level_basis(-gravity)


def candidates(gate, tick, feet, gravity, angular, reason, issued, requested, heights_history):
    target = gate.tread[0]
    if (gate.phase[0] != "step" or target is None or target.rise <= 0 or not gate.valid_frame[0]
            or tick-gate.frame_tick > 25 or tick-target.last_observed_tick>gate.max_target_age_ticks
            or requested <= 0 or -gravity[2]<.94 or np.linalg.norm(angular[:2])>=1.7):
        heights_history.clear()
        return issued, issued
    marks = local_marks(feet,gravity)
    dist = (marks[...,0]-target.slope*marks[...,1]-target.front)/np.hypot(1.,target.slope) + _RADIUS
    bottom = marks[...,2]-_RADIUS
    near = dist[:,2:5].max(axis=1)
    low = bottom[:,2:5].min(axis=1) < target.target_z+.013
    sole = bottom.min(axis=1)-(target.target_z-target.rise)
    heights_history.append(sole.copy())
    heights_history[:] = heights_history[-3:]
    # Soft-cap only forward commands with a low toe 85..180 mm behind the observed front edge.
    # Existing zeros are retained. The prespecified monotone cap reaches 0.20 m/s at 85 mm.
    slowed = issued
    if issued>0 and reason in ("swing_monitor","waiting_for_liftoff","observed_opposite_liftoff"):
        for gap, exposed in zip(-near,low):
            if exposed and .085 <= gap < .180:
                cap=.20 + (.50-.20)*(gap-.085)/(.180-.085)
                slowed=min(slowed,cap)
    released = issued
    owner = gate.swing[0]
    if (issued != 0 or reason != "low_toe_at_lip" or owner is None or len(heights_history)!=3):
        return slowed,released
    other = 1 - owner
    # Treat a near-flat toe as stance only with consistent estimated departure height for 40 ms.
    # Keep an airborne toe with little top clearance out of the full 85 mm danger envelope.
    y=np.stack(heights_history)
    if (np.max(np.abs(y[:,owner]))<=.012 and np.ptp(y[:,owner])<=.004 and sole[other]>=.025
            and y[-1,other]-y[-2,other]>=.002 and not gate.crossed[0].any()
            and near[other] <= -.105):
        released=min(requested,.20)
    return slowed,released


def run(receipt):
    meta=json.loads(receipt.read_bytes())
    raw=receipt.parent/meta["dataset"]["path"]
    if digest(receipt)!=receipt.parent.name or digest(raw)!=meta["dataset"]["sha256"]:
        raise ValueError('Changed receipt or raw data')
    names="""action_slot action_episode_tick action_command action_requested_command action_observed_gravity
        action_observed_angular action_entry_reason physics_slot physics_accepted_tick physics_foot_pose
        physics_torso_pose physics_foot_surface_load physics_ascent_levels depth_slot depth_exposure_tick depth_raw_axial_m""".split()
    with np.load(raw,allow_pickle=False) as archive:
        data={k:archive[k] for k in names}
    camera=load_config(Path('/workspace/stair-model'))['scene']['camera']
    rows=[]
    for lane in meta['lanes']:
        if lane['course']=='down':
            continue
        geom=lane['course_geometry']['geometry']
        i=lane['slot']
        pp=data['physics_slot']==i
        actions=np.flatnonzero(data['action_slot']==i)
        frames=np.flatnonzero(data['depth_slot']==i)
        torso=np.concatenate(([np.float32(lane['initial_state']['torso_pose'])],data['physics_torso_pose'][pp]))
        feet=np.concatenate(([np.float32(lane['initial_state']['foot_pose'])],data['physics_foot_pose'][pp]))
        levels=np.r_[0,data['physics_ascent_levels'][pp]]
        loads=data['physics_foot_surface_load'][pp][:,:,:,0].sum(axis=2)
        gate=WaypointEntryReadiness(1,camera,recover_to_view=True)
        hist=[];events=[]; cursor=0; maxerr=0.; low_starts=[]; prior=0.; previous_slowed=0.; prior_reason=""
        for k in actions:
            tick=int(data['action_episode_tick'][k])
            while cursor < len(frames) and data['depth_exposure_tick'][frames[cursor]]<=tick:
                j=frames[cursor]; ex=int(data['depth_exposure_tick'][j]); cursor+=1
                gate.capture(ex,data['depth_raw_axial_m'][j:j+1],torso[ex:ex+1,3:],relative_feet(torso[ex],feet[ex])[None])
            request=data['action_requested_command'][k:k+1]
            gravity,angular=data['action_observed_gravity'][k:k+1],data['action_observed_angular'][k:k+1]
            local=relative_feet(torso[tick],feet[tick])
            actual=gate.command(tick,request,gravity,angular,local[None])[0]
            reason=gate.last[0]['reason']
            err=float(np.max(abs(actual - data['action_command'][k])))
            maxerr=max(maxerr,err)
            if err>2e-6 or reason!=data['action_entry_reason'][k].decode():
                raise ValueError((i,tick,reason,err))
            issued=float(actual[0])
            cap,release=candidates(gate,tick,local,gravity[0],angular[0],reason,issued,float(request[0,0]),hist)
            if issued==0 and reason=='low_toe_at_lip' and prior>0:
                low_starts.append(dict(tick=tick,original_jump_m_s=prior,earlier_cap_jump_m_s=previous_slowed,
                                       previous_reason=prior_reason))
            for name,new in (('earlier_cap',cap),('bilateral_owner',release)):
                if abs(new-issued)<=1.e-6:
                    continue
                # Score the next observed control interval with true collider geometry/loads; never used by candidates.
                end=min(tick+10,len(torso)-1)
                next_pose=feet[tick+1:end+1]
                world=next_pose[:,:,None,:3]+_rotate(next_pose[:,:,None,3:],_POINTS)
                dx=world[...,0]+_RADIUS-geom['start_x_m']
                dz=world[...,2]-_RADIUS-lane['rise_m']
                inside=((dx>-.085)&(dx<.012)&(dz<.013)).any(axis=2)
                airborne=loads[tick:end]==0
                events.append(dict(candidate=name,tick=tick,old_vx=issued,new_vx=float(new),reason=reason,
                                   before_first_support=bool(levels[tick]==0),
                                   any_true_free_low_in_next_interval=bool(np.any(airborne&inside))))
            prior=issued;previous_slowed=cap;prior_reason=reason
        rows.append(dict(slot=i,course=lane['course'],height_m=lane['rise_m'],going_m=lane['going_m'],
                         outcome=lane['outcome'],first_stable=bool(levels[-1]>=1),actions=len(actions),
                         max_baseline_error=maxerr,low_starts=low_starts,changes=events))
    counts={}
    for name in ('earlier_cap','bilateral_owner'):
        events=[(r,e) for r in rows for e in r['changes'] if e['candidate']==name]
        counts[name]=dict(changed_commands=len(events),changed_lanes=len({r['slot'] for r,e in events}),
                          changed_before_later_stable_support_lanes=len({r['slot'] for r,e in events if r['first_stable'] and e['before_first_support']}),
                          changed_intervals_with_true_free_low_foot=sum(e['any_true_free_low_in_next_interval'] for r,e in events))
    stops=[s for r in rows for s in r['low_starts']]
    return dict(receipt=str(receipt),raw_sha256=meta["dataset"]["sha256"],checkpoint_sha256=meta["checkpoint_sha256"],
                lanes=len(rows),reproduced_actions=sum(r['actions'] for r in rows),max_baseline_error=max(r['max_baseline_error'] for r in rows),
                low_toe_stops_from_positive=len(stops),
                reduced_jumps_with_earlier_cap=int(sum(s['original_jump_m_s']-s['earlier_cap_jump_m_s']>1e-6 for s in stops)),
                counts=counts, rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(run(args.receipt),indent=2,allow_nan=False)+'\n')
