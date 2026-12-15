"""Recompute lane-relative lateral bias and signed heading at fixed physical endpoints."""
from hashlib import file_digest
import argparse
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_first_contact import analyze


def yaw(pose):
    w,x,y,z = pose[:,3:7].astype(np.float64).T
    return np.rad2deg(np.unwrap(np.arctan2(2*(w*z+x*y), w*w+x*x-y*y-z*z)))


def describe(rows):
    def stat(key):
        a = np.array([row[key] for row in rows if row[key] is not None])
        if not len(a):
            return None
        return dict(mean=float(a.mean()), median=float(np.median(a)), positive=int((a>0).sum()),
                    mean_absolute=float(np.abs(a).mean()), n=len(a))
    return {k:stat(k) for k in rows[0] if k not in ("slot","course","outcome","rise_m","going_m")}


def score(receipt):
    record=json.loads(receipt.read_bytes())
    with receipt.open('rb') as source:
        if file_digest(source, 'sha256').hexdigest()!=receipt.parent.name:
            raise ValueError("Changed manifest")
    first=analyze(receipt)  # Verifies the raw data checksum and onset of the first recorded stair contact.
    if len(first)!=75 or record['policy_mode']!='student_mean' or record['physics_dt_s']!=.002:
        raise ValueError("Expected deterministic native 75-condition panel")
    path=receipt.parent/record['dataset']['path']
    with np.load(path,allow_pickle=False) as archive:
        physics_ticks,slots,torso,root,q,action_ticks,action_slots,command = (
            archive[k] for k in ('physics_accepted_tick','physics_slot','physics_torso_pose','physics_root',
                                 'physics_q','action_episode_tick','action_slot','action_command'))
    names=record['physics_joint_order']
    joints={joint:[names.index(f'{side}_{joint}_roll_joint') for side in ('left','right')] for joint in ('hip','ankle')}
    rows=[]
    for lane,event in zip(record['lanes'],first,strict=True):
        i=lane['slot']
        idx=slots==i
        at=action_slots==i
        ticks=physics_ticks[idx]; cmd=command[at].astype(np.float64)
        if not np.array_equal(ticks,np.arange(1,lane['accepted_ticks']+1)) or lane['course_geometry']['course_heading']!=[1.,0.,0.]:
            raise ValueError("Discontinuous physics clock or rotated course")
        row=dict(slot=i,course=lane['course'],rise_m=lane['rise_m'],going_m=lane['going_m'],outcome=lane['outcome'],
                 duration_s=float(ticks[-1]*.002), first_hit=event['collision_on_first_stair_contact'],
                 safe=int(lane['outcome']=='complete'))
        for key,poses in (('torso',torso[idx]),('root',root[idx])):
            angle=yaw(poses); y_cm=(poses[:,1].astype(np.float64)-lane['lane_world_y_m'])*100
            # Accepted tick 500 is exactly 1.000 s, immediately before the first nonzero request.
            for tag,t in [('stand',500),('at_1_5s',750),('pre_first',None if not event['first_stair_contact_tick'] else event['first_stair_contact_tick']-1),
                          ('final',int(ticks[-1]))]:
                eligible=t is not None and 1<=t<=ticks[-1]
                row[f'{key}_{tag}_yaw_deg']=float(angle[t-1]) if eligible else None
                row[f'{key}_{tag}_y_cm']=float(y_cm[t-1]) if eligible else None
            row[f'{key}_walk_delta_yaw_deg']=float(angle[-1]-angle[499]) if ticks[-1]>=500 else None
            row[f'{key}_walk_delta_y_cm']=float(y_cm[-1]-y_cm[499]) if ticks[-1]>=500 else None
        for name,indices in joints.items():
            roll_sum=q[idx][:,indices].astype(np.float64).sum(axis=1)
            row[f'{name}_roll_sum_mean_rad']=float(roll_sum.mean())
            row[f'{name}_roll_sum_walking_mean_rad']=float(roll_sum[ticks>=500].mean()) if ticks[-1]>=500 else None
            row[f'{name}_roll_sum_at_stand_rad']=float(roll_sum[499]) if len(roll_sum)>=500 else None
            row[f'{name}_roll_sum_final_rad']=float(roll_sum[-1])
        walk=action_ticks[at]>=500
        for label,axis in [('vy',1),('wz',2)]:
            row[f'mean_command_{label}']=float(cmd[:,axis].mean())
            row[f'walk_command_{label}']=float(cmd[walk,axis].mean()) if walk.any() else None
        rows.append(row)
    return dict(run=record['run_id'], checkpoint_sha256=record['checkpoint_sha256'], seed=record['seed'],
                receipt=str(receipt), receipt_sha256=receipt.parent.name, raw=str(path), raw_sha256=record['dataset']['sha256'],
                summary=describe(rows), by_course={k:describe([r for r in rows if r['course']==k]) for k in ('up','down','continuous')},rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(score(args.receipt),indent=2,allow_nan=False)+'\n')
