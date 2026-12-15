"""Reconstruct material safety outcomes, operator inputs, and finite entry recovery from three frozen panels."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from simulation.isaaclab.stair_entry_recovery_panel import compare, digest, score
from simulation.isaaclab.stair_slip import MATERIAL_GAIT_RULE_ID, slip_report_valid


def audit(path):
    report = score(path)
    receipt = json.loads(path.read_bytes())
    assert digest(path) == path.parent.name
    assert digest(Path(receipt['checkpoint_path'])) == receipt['checkpoint_sha256']
    assert receipt['gait_rule_id'] == MATERIAL_GAIT_RULE_ID
    assert len({(l['course'], l['rise_m'], l['going_m']) for l in receipt['lanes']}) == 75
    assert receipt['physics_dt_s'] == .002
    raw_path=path.parent / receipt['dataset']['path']
    with np.load(raw_path,allow_pickle=False) as z:
        fields=('action_slot action_episode_tick action_command action_requested_command action_entry_reason '
                'action_entry_phase action_entry_edge_m action_entry_first_tread_front_m '
                'physics_slot physics_accepted_tick physics_torso_pose')
        d={k:z[k] for k in fields.split()}
        if 'action_entry_waypoint_origin_m' in z.files:
            d['action_entry_waypoint_origin_m']=z['action_entry_waypoint_origin_m']
    total=Counter()
    per_lane=[]
    for row,lane in zip(report['lanes'],receipt['lanes'],strict=True):
        slot=lane['slot']; assert row['slot']==slot
        if lane['success']: assert slip_report_valid(lane['support'],lane['accepted_ticks'])
        acts=d['action_slot']==slot; phys=d['physics_slot']==slot
        ticks=d['action_episode_tick'][acts]; reasons=d['action_entry_reason'][acts].astype(str)
        requested=d['action_requested_command'][acts,0]; vx=d['action_command'][acts,0]
        blocked=(requested>0)&(np.abs(vx)<1e-7)&np.isin(d['action_entry_phase'][acts],[b'step',b'align'])
        poses=np.vstack([lane['initial_state']['torso_pose'],d['physics_torso_pose'][phys]])
        assert np.array_equal(d['physics_accepted_tick'][phys],np.arange(1,len(poses)))
        recovery=reasons=='retreat_on_departure'
        idx=np.flatnonzero(recovery)
        segments=[]
        if len(idx):
            for part in np.split(idx,np.flatnonzero(np.diff(idx)!=1)+1):
                t0=int(ticks[part[0]]); t1=min(int(ticks[part[-1]])+10,lane['accepted_ticks'])
                segments.append(dict(start_tick=t0,end_tick=t1,torso_dx_m=float(poses[t1,0]-poses[t0,0])))
        observations=[]
        for j in np.flatnonzero(np.isin(reasons,['reacquired_entry','retry_visual_alignment','entry_reacquisition_failed'])):
            t=int(ticks[j]); edge=d['action_entry_edge_m'][acts][j]
            front=d['action_entry_first_tread_front_m'][acts][j]
            observations.append(dict(tick=t,reason=str(reasons[j]),
                seen_front_m=float(edge) if np.isfinite(edge) else None,
                tracked_front_m=float(front) if np.isfinite(front) else None))
        total.update(blocked_decisions=int(blocked.sum()),low_toe=int((reasons=='low_toe_at_lip').sum()),
                     lost=int((reasons=='first_tread_localization_lost').sum()),lanes_reversed=int(bool(len(idx))),
                     lanes_reacquired=int(bool((reasons=='reacquired_entry').any())),
                     explicit_unrecovered=int(lane['outcome']=='entry_reacquisition_failed'),
                     deadline=int(lane['outcome']=='deadline'))
        per_lane.append(dict(slot=slot,course=lane['course'],rise_m=lane['rise_m'],going_m=lane['going_m'],
            reached=row['reached'],first_collision=row['first_collision'],stable=row['first_stable'],safe=row['safe'],
            outcome=lane['outcome'],ascending=lane['support']['ascent_levels'],descending=lane['support']['descent_levels'],
            dwell_s=lane['support']['stopped_s'],bilateral_s=lane['support']['bilateral_stop_contact_s'],
            blocked=int(blocked.sum()),low_toe=int((reasons=='low_toe_at_lip').sum()),
            localization_lost=int((reasons=='first_tread_localization_lost').sum()),
            retreat_segments=segments,recovery_events=observations))
    return dict(mode=report['mode'],seed=report['seed'],checkpoint_sha256=report['checkpoint_sha256'],
                receipt=str(path),receipt_sha256=digest(path),dataset_sha256=report['dataset_sha256'],
                overall=report['overall'],by_course=report['by_course'],gate=total,lanes=per_lane)


def paired(a,b):
    comparison=compare(Path(a['receipt']),Path(b['receipt']))
    left=json.loads(Path(a['receipt']).read_bytes())
    right=json.loads(Path(b['receipt']).read_bytes())
    assert left['gait_rule_id']==right['gait_rule_id']
    assert left['behavior_policy_sha256']==right['behavior_policy_sha256']
    assert left['policy_mode']==right['policy_mode']=='student_mean'
    output={}
    for k in ('reached','first_collision','stable','safe','outcome'):
        output[k]=dict(Counter(str(x[k])+' -> '+str(y[k]) for x,y in zip(a['lanes'],b['lanes'],strict=True)))
    result={k:v for k,v in comparison.items() if k!='terminal_outcome_changes'}
    # The historical v3 operator deliberately stops in the middle of the v4/v5 route.
    # Compare actual exogenous requests on every common active tick, split at 5.9 s.
    data=[]
    for item in (left,right):
        parent=Path(a['receipt'] if item is left else b['receipt']).parent
        with np.load(parent/item['dataset']['path']) as z:
            data.append({k:z[k] for k in ('action_slot','action_episode_tick','action_requested_command')})
    intervals=Counter()
    for slot in range(75):
        selects=[np.flatnonzero(d['action_slot']==slot) for d in data]; n=min(map(len,selects))
        req=[d['action_requested_command'][idx[:n]] for d,idx in zip(data,selects)]
        clock=[d['action_episode_tick'][idx[:n]] for d,idx in zip(data,selects)]
        assert np.array_equal(*clock)
        equal=(req[0]==req[1]).all(axis=1)
        for name,mask in [('before_5p9s',clock[0]<2950),('after_5p9s',clock[0]>=2950)]:
            intervals[name+'_decisions']+=int(mask.sum())
            intervals[name+'_different_requests']+=int((mask&~equal).sum())
    result.update(outcome_transitions=output,requested_speed_comparison=intervals)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('v3',type=Path);p.add_argument('v4',type=Path);p.add_argument('v5',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); r=[audit(path) for path in (args.v3,args.v4,args.v5)]
    out=dict(arms=r,v3_vs_v5=paired(r[0],r[2]),v4_vs_v5=paired(r[1],r[2]))
    args.output.write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
