# Author: Codex (IIC)
"""Measure course-relative yaw, lateral offset, bilateral support and actual commands."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from simulation.isaaclab.stair_first_contact import analyze
from simulation.isaaclab.stair_heading_reward import HEADING_REWARD_SPEC


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def circular_deg(rad):
    return float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))))


def support_cycles(load, threshold):
    # Mid/double support is ambiguous. Use onsets of dominant stances with at
    # least 40 ms of sustained load. A complete cycle has three alternating onsets.
    dominant = np.argmax(load, axis=1)
    stance = np.where((load.max(axis=1) >= threshold) &
                      (load.max(axis=1) > .60 * load.sum(axis=1)), dominant, -1)
    bounds = np.r_[0, np.flatnonzero(np.diff(stance)) + 1, len(stance)]
    onsets = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end-start >= 20 and stance[start] >= 0 and (not onsets or onsets[-1][1] != stance[start]):
            onsets.append((start, stance[start]))
    # A half-step lasting >0.8s often includes a wait; exclude such spans from walking-cycle comparisons.
    return [(int(side), slice(start,end)) for (start,side),(middle,_),(end,_) in zip(onsets,onsets[1:],onsets[2:])
            if max(middle-start,end-middle) <= 400]


def filtered(v, initial, tau):
    alpha = -np.expm1(-.002/tau)
    return lfilter([alpha], [1,alpha-1], v, zi=[initial*(1-alpha)])[0]


def course_errors(h, pos_cm, initial):
    w,x,y,z = initial[3:]
    h0 = np.arctan2(2.*(w*z+x*y),w*w+x*x-y*y-z*z)
    yaw = filtered(np.unwrap(h), h0, HEADING_REWARD_SPEC["filter_time_constant_s"])
    if np.max(np.abs(np.diff(np.r_[h0, np.unwrap(h)]))) >= np.pi:
        raise ValueError("Unexpected heading discontinuity across adjacent physics ticks")
    avg = filtered(pos_cm, initial[1], HEADING_REWARD_SPEC["filter_time_constant_s"])
    residual = pos_cm-avg
    # Decayed maximum of positive and negative residuals; a monotonic drift has no opposite peak.
    weight = np.exp(np.arange(len(h))*.002/HEADING_REWARD_SPEC["peak_decay_time_s"])
    pos = np.maximum.accumulate(np.maximum(0.,residual) * weight)/weight
    neg = np.maximum.accumulate(np.maximum(0.,-residual) * weight)/weight
    return np.rad2deg(np.arctan2(np.sin(yaw),np.cos(yaw))), avg, residual, np.minimum(pos,neg)


def describe(values):
    v = np.asarray(values, dtype=np.float64)
    if not len(v):
        return None
    return dict(n=int(v.size), median=float(np.median(v)), min=float(v.min()), max=float(v.max()),
                p10=float(np.quantile(v,.1)), p90=float(np.quantile(v,.9)), p95=float(np.quantile(v,.95)))


def report(rows):
    reached = [r for r in rows if r['at_contact']]
    def measure(points, field):
        return describe([p[field] for p in points if p.get(field) is not None])
    post=[r['post_contact'] for r in rows if r.get('post_contact')]
    def summary(field, key):
        return measure([r[key] for r in rows if r.get(key)], field)
    return dict(episodes=len(rows), reached=len(reached), first_hits=sum(r['first_hit'] for r in rows),
                safe=sum(r['outcome']=='complete' for r in rows), terminals=Counter(r['outcome'] for r in rows),
                first_yaw_deg=summary('yaw_deg','at_contact'), first_offset_cm=summary('y_cm','at_contact'),
                contact_time_s=summary('t_s','at_contact'),
                yaw_left_at_contact=sum(r['at_contact']['yaw_deg']>0 for r in reached),
                position_left_at_contact=sum(r['at_contact']['y_cm']>0 for r in reached),
                precontact_200ms_signed_yaw_deg=summary('yaw_deg','last_200ms'),
                precontact_200ms_abs_signed_yaw_deg=summary('abs_signed_yaw_deg','last_200ms'),
                precontact_200ms_y_cm=summary('y_cm','last_200ms'),
                cycle_signed_yaw_deg=summary('yaw_deg','cycle'),
                cycle_abs_signed_yaw_deg=summary('abs_signed_yaw_deg','cycle'),
                cycle_lateral_drift_cm=summary('drift_cm','cycle'),
                cycle_yaw_residual_p95_deg=summary('yaw_residual_p95_deg','cycle'),
                cycle_duration_s=summary('duration_s','cycle'),
                cycle_y_range_detrended_cm=summary('y_range_detrended_cm','cycle'),
                cycle_peak_abs_y_residual_cm=summary('peak_abs_y_residual_cm','cycle'),
                cycle_peak_abs_roll_deg=summary('peak_abs_roll_deg','cycle'),
                cycle_both_direction_excursion_cm=summary('both_direction_excursion_cm','cycle'),
                peak_two_sided_sway_cm=summary('peak_sway_cm','straight'),
                mean_two_sided_sway_cm=summary('mean_sway_cm','straight'),
                peak_filtered_abs_offset_cm=summary('peak_abs_offset_cm','straight'),
                mean_filtered_abs_yaw_deg=summary('mean_abs_yaw_deg','straight'),
                mean_filtered_abs_offset_cm=summary('mean_abs_offset_cm','straight'),
                peak_abs_roll_deg=summary('peak_abs_roll_deg','straight'),
                after_first_contact=dict(lanes=len(post),accepted_forward_ticks=sum(r['ticks'] for r in post),
                    mean_filtered_abs_yaw_deg=measure(post,'mean_abs_yaw_deg'),
                    mean_filtered_abs_offset_cm=measure(post,'mean_abs_offset_cm'),peak_bilateral_sway_cm=measure(post,'peak_sway_cm')),
                yaw_penalized_lanes=sum(r['straight']['yaw_over_ticks']>0 for r in rows if r['straight']),
                drift_penalized_lanes=sum(r['straight']['drift_over_ticks']>0 for r in rows if r['straight']),
                sway_penalized_lanes=sum(r['straight']['sway_over_ticks']>0 for r in rows if r['straight']),
                straight_ticks=sum(r['straight']['ticks'] for r in rows if r['straight']),
                yaw_penalized_ticks=sum(r['straight']['yaw_over_ticks'] for r in rows if r['straight']),
                drift_penalized_ticks=sum(r['straight']['drift_over_ticks'] for r in rows if r['straight']),
                sway_penalized_ticks=sum(r['straight']['sway_over_ticks'] for r in rows if r['straight']),
                raw_symmetric_heading_cost=sum(r['straight']['heading_cost'] for r in rows if r['straight']),
                raw_symmetric_drift_cost=sum(r['straight']['drift_cost'] for r in rows if r['straight']),
                raw_symmetric_sway_cost=sum(r['straight']['sway_cost'] for r in rows if r['straight']),
                at_1_25s_yaw_deg=summary('yaw_deg','t_1_25s'),
                at_1_25s_offset_cm=summary('y_cm','t_1_25s'),
                precontact_or_failure_phase_abs_yaw_deg=summary('mean_abs_yaw_deg','approach'),
                precontact_or_failure_phase_signed_yaw_deg=summary('mean_signed_yaw_deg','approach'),
                precontact_or_failure_phase_offset_cm=summary('mean_y_cm','approach'),
                at_contact_fraction_over_1_5_deg=sum(abs(r['at_contact']['yaw_deg'])>1.5 for r in reached)/len(reached) if reached else None,
                decisions=sum(r['decisions'] for r in rows),
                external_nonzero_vy=sum(r['external_nonzero_vy'] for r in rows),
                external_nonzero_wz=sum(r['external_nonzero_wz'] for r in rows),
                delivered_nonzero_vy=sum(r['delivered_nonzero_vy'] for r in rows),
                delivered_nonzero_wz=sum(r['delivered_nonzero_wz'] for r in rows),
                precontact_yaw_correction_opposing=sum(r['yaw_correction_opposed'] for r in rows),
                precontact_yaw_correction_pairs=sum(r['yaw_correction_pairs'] for r in rows),
                precontact_lateral_correction_opposing=sum(r['lateral_correction_opposed'] for r in rows),
                precontact_lateral_correction_pairs=sum(r['lateral_correction_pairs'] for r in rows))


def grade(receipt, panel=None):
    manifest=json.loads(receipt.read_text())
    source=receipt.parent/manifest['dataset']['path']
    contacts=analyze(receipt)  # validates dataset hash and every terminal collision witness
    assert manifest['status']=='recorded' and manifest['policy_mode']=='student_mean'
    assert manifest['physics_dt_s']==.002 and len(contacts)==len(manifest['lanes'])==75
    if panel:
        fixed=json.loads(panel.read_text())
        assert fixed['checkpoint_sha256']==manifest['checkpoint_sha256']
        assert fixed['raw']['receipt_sha256']==digest(receipt)
        assert all(c['first_stair_contact_tick']==v['first_stair_contact_tick'] for c,v in zip(contacts,fixed['cells'],strict=True))
    names=['physics_slot','physics_accepted_tick','physics_torso_pose','physics_heading_forward_x','action_slot',
           'action_episode_tick','action_command','action_requested_command','action_entry_phase']
    with np.load(source,allow_pickle=False) as archive:
        pslot,ticks,pose,forward_component,aslot,atick,cmd,requested,phase=(archive[n] for n in names)
        # Last 3 inputs of the velocity_commands history (three channels, eight frames).
        actor_cmd=archive['action_body_history'][:,69:72]
        assert np.array_equal(actor_cmd,cmd)
        loads=archive['physics_foot_surface_load'][:,:,:,1].sum(axis=2)
    w,x,y,z=pose[:,3:].astype(np.float64).T
    fx=1.-2*(y*y+z*z)
    assert np.max(np.abs(forward_component-fx))<2e-6
    yaw=np.arctan2(2*(w*z+x*y),w*w+x*x-y*y-z*z)
    roll=np.rad2deg(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
    ys=pose[:,1].astype(np.float64)
    spec=HEADING_REWARD_SPEC
    dead=np.array([spec['yaw_deadband_deg'],100*spec['drift_deadband_m'],100*spec['sway_deadband_m']])
    span=np.array([spec['yaw_saturation_deg'],100*spec['drift_saturation_m'],100*spec['sway_saturation_m']])-dead
    caps=np.array([spec['yaw_max_cost_per_s'],spec['drift_max_cost_per_s'],spec['sway_max_cost_per_s']])
    rows=[]
    for lane,first in zip(manifest['lanes'],contacts,strict=True):
        i=lane['slot']; assert lane['course_geometry']['course_heading']==[1.,0.,0.]
        end=lane['accepted_ticks']; contact=first['first_stair_contact_tick']
        pp=pslot==i; ap=aslot==i; t=ticks[pp]; a=atick[ap]
        if not np.array_equal(t,np.arange(1,end+1)):
            raise ValueError(f'Bad raw physics ticks for slot {i}')
        h=yaw[pp]; pos=(ys[pp]-lane['lane_world_y_m'])*100
        c,req=cmd[ap],requested[ap]; ix=contact-2 if contact is not None and contact>1 else None
        row=dict(slot=i,course=lane['course'],rise_m=lane['rise_m'],going_m=lane['going_m'],outcome=lane['outcome'],
                 first_hit=first['collision_on_first_stair_contact'],at_contact=None,last_200ms=None,cycle=None,
                 t_1_25s=None,approach=None,straight=None,post_contact=None,decisions=len(a),
                 external_nonzero_vy=int(np.count_nonzero(req[:,1])),external_nonzero_wz=int(np.count_nonzero(req[:,2])),
                 delivered_nonzero_vy=int(np.count_nonzero(c[:,1])),delivered_nonzero_wz=int(np.count_nonzero(c[:,2])))
        initial=np.array(lane['initial_state']['torso_pose'],dtype=np.float64)
        initial[1]=(initial[1]-lane['lane_world_y_m'])*100
        fh, fy, residual, sway=course_errors(h,pos,initial)
        actions=np.searchsorted(a,t-1,side='right')-1
        assert (actions>=0).all()
        gate=(req[actions,0]>0)&(req[actions,1:]==0).all(axis=1)
        if np.any(gate):
            yh=np.abs(fh[gate]); yf=np.abs(fy[gate]); sw=sway[gate]
            cost=-.002*caps*np.clip((np.column_stack([yh,yf,sw])-dead)/span,0,1).sum(axis=0)
            row['straight']=dict(ticks=int(gate.sum()),yaw_over_ticks=int(sum(yh>dead[0])),drift_over_ticks=int(sum(yf>dead[1])),
                sway_over_ticks=int(sum(sw>dead[2])),mean_abs_yaw_deg=float(yh.mean()),mean_abs_offset_cm=float(yf.mean()),
                peak_abs_offset_cm=float(yf.max()),peak_sway_cm=float(sw.max()),mean_sway_cm=float(sw.mean()),
                peak_abs_roll_deg=float(np.abs(roll[pp][gate]).max()),
                heading_cost=float(cost[0]),drift_cost=float(cost[1]),sway_cost=float(cost[2]))
        if contact is not None and (post:=gate&(t>contact)).any():
            row['post_contact']=dict(ticks=int(post.sum()),mean_abs_yaw_deg=float(np.mean(abs(fh[post]))),
                                     mean_abs_offset_cm=float(np.mean(abs(fy[post]))),peak_sway_cm=float(sway[post].max()))
        if end>=625:
            row['t_1_25s']=dict(yaw_deg=float(np.rad2deg(h[624])),y_cm=float(pos[624]))
        if ix is not None:
            row['at_contact']=dict(yaw_deg=float(np.rad2deg(h[ix])),y_cm=float(pos[ix]),t_s=contact*.002)
            if ix>=99:
                sl=slice(ix-99,ix+1); ha=circular_deg(h[sl])
                row['last_200ms']=dict(yaw_deg=ha,abs_signed_yaw_deg=abs(ha),y_cm=float(pos[sl].mean()))
        forward=a[req[:,0]>0]
        lo=int(forward[0]) if len(forward) else end+1
        stop=contact if contact is not None else end+1
        walk=(t>=lo)&(t<stop)
        action=(a>=lo)&(a<stop)&(a>=1)&(a<=end)
        ah=np.rad2deg(h[a[action]-1]); ay=pos[a[action]-1]
        cm=c[action]
        jy=(abs(ah)>.01)&(abs(cm[:,2])>.0001); jl=(abs(ay)>1)&(abs(cm[:,1])>.0001)
        row.update(yaw_correction_pairs=int(sum(jy)),yaw_correction_opposed=int(sum(cm[jy,2]*ah[jy]<0)),
                   lateral_correction_pairs=int(sum(jl)),lateral_correction_opposed=int(sum(cm[jl,1]*ay[jl]<0)))
        if np.any(walk):
            row['approach']=dict(mean_signed_yaw_deg=circular_deg(h[walk]), mean_abs_yaw_deg=float(np.rad2deg(abs(h[walk])).mean()),
                                 mean_y_cm=float(pos[walk].mean()), duration_s=int(walk.sum())*.002)
        if ix is not None and np.any(walk):
            cycles=support_cycles(loads[pp][walk],lane['support']['support_threshold_n'])
            if cycles:
                cycle=cycles[-1][1]
                yc=h[walk][cycle]; pc=pos[walk][cycle]; mean=circular_deg(yc)
                angle_residual=np.angle(np.exp(1j*(yc-np.deg2rad(mean))))
                detrended=pc-np.linspace(pc[0],pc[-1],len(pc))
                peak_up=float(np.max(pc-np.minimum.accumulate(pc)))
                peak_down=float(np.max(np.maximum.accumulate(pc)-pc))
                row['cycle']=dict(yaw_deg=mean,abs_signed_yaw_deg=abs(mean),drift_cm=float(pc[-1]-pc[0]),
                                  yaw_residual_p95_deg=float(np.quantile(np.rad2deg(abs(angle_residual)),.95)),
                                  duration_s=len(yc)*.002,y_range_detrended_cm=float(np.ptp(detrended)),
                                  peak_abs_roll_deg=float(np.max(abs(roll[pp][walk][cycle]))),
                                  peak_abs_y_residual_cm=float(np.max(abs(residual[walk][cycle]))),
                                  both_direction_excursion_cm=min(peak_up,peak_down))
        rows.append(row)
    return dict(receipt=str(receipt.resolve()),receipt_sha256=digest(receipt),dataset_sha256=manifest['dataset']['sha256'],
                reward_calibration=spec,run_id=manifest['run_id'],checkpoint_sha256=manifest['checkpoint_sha256'],policy_mode=manifest['policy_mode'],
                command=manifest['lanes'][0]['course_geometry']['command_experiment'],seed=manifest['seed'],
                metrics_definition=dict(positive='World +y and positive torso yaw are left looking along +x, relative to the lane center.',
                first='Torso at last accepted 2ms tick strictly before first physical tread/departure-lip contact, only reached lanes.',
                approach='Every lane from first external forward request to first contact or termination; includes any intervening stops.',
                cycle='Last dominant left-right-left or right-left-right foot-support onsets before contact. At least 40ms sustained >=60% share, above recorded load threshold; ends at next same-side onset; half-cycle must be <=0.8s. Positive lateral drift is left.',
                sway='For all commanded intervals in all phases, remove 0.20s EMA from lane-centered y, compute positive/negative decaying peaks (0.80s) and take their minimum. Integrate three clipped-linear proposed costs per 2ms accepted tick, gated by unmodified external straight command. For gait cycle comparison also report detrended peak-to-peak y, peak roll and smaller of the two opposing within-cycle excursions.',
                correction='At the same physics tick before contact or termination; ignore yaw within .01 degrees, y within 1cm, and delivered corrections of magnitude <=.0001.',
                yaw='Signed atan2 of torso +x horizontal world components from wxyz quaternion, independent of roll/pitch. Course direction from scene read only for this measurement.',
                fixed_time='At t=1.25s (0.25s after nominal first forward); excludes lanes terminated before this point.'),
                external_command_min=requested.min(axis=0).tolist(),external_command_max=requested.max(axis=0).tolist(),
                delivered_command_min=cmd.min(axis=0).tolist(),delivered_command_max=cmd.max(axis=0).tolist(),
                verified_actor_current_command_rows=len(cmd),phase_delivered={
                    b.decode():dict(decisions=int(sum(phase==b)),vy_nonzero=int(np.count_nonzero(cmd[phase==b,1])),
                                    wz_nonzero=int(np.count_nonzero(cmd[phase==b,2]))) for b in np.unique(phase)},
                overall=report(rows),by_course={c:report([r for r in rows if r['course']==c]) for c in ('up','down','continuous')},
                by_first_contact={c:report([r for r in rows if r['at_contact'] and bool(r['first_hit'])==v])
                                  for c,v in [('collision',True),('clear',False)]},per_slot=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt',type=Path); parser.add_argument('output',type=Path); parser.add_argument('--panel',type=Path)
    args=parser.parse_args()
    result=grade(args.receipt,args.panel)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp=args.output.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');temp.replace(args.output)
    print({k:v for k,v in result['overall'].items() if isinstance(v,(int,float))})
