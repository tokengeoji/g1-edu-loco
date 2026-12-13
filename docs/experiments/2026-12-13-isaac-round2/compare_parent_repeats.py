"""Trace the first physical difference between independent strict same-policy evaluations."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


def digest(p):
    with p.open('rb') as s:
        return file_digest(s,'sha256').hexdigest()


def load(path):
    manifest = json.loads(path.read_bytes())
    raw = path.parent / manifest['dataset']['path']
    if digest(path)!=path.parent.name or digest(raw)!=manifest['dataset']['sha256']:
        raise ValueError('Archive integrity check failed')
    keys = ['physics_accepted_tick','physics_foot_surface_load','physics_q','physics_dq','physics_applied_torque',
            'physics_torso_pose','physics_slot','action_slot','action_episode_tick','action_raw_action',
            'action_command','action_body_history','action_depth_history_sha256']
    with np.load(raw,allow_pickle=False) as z:
        data = {k:z[k] for k in keys}
    return manifest, data


def report(paths):
    pair = [load(p) for p in paths]
    metas = [m for m,_ in pair]
    if {m['policy_mode'] for m in metas}!={'student_mean'} or len({m['checkpoint_sha256'] for m in metas})!=1:
        raise ValueError('Requires repeat fixed evaluations of identical weights')
    flags = ['physics_foot_surface_load','physics_q','physics_dq','physics_applied_torque',
             'physics_torso_pose','action_raw_action','action_command','action_body_history','action_depth_history_sha256']
    lanes=[]
    for a,b in zip(metas[0]['lanes'],metas[1]['lanes'],strict=True):
        i = a['slot']
        if any(a[k]!=b[k] for k in ('slot','rise_m','going_m','course','initial_state','lane_world_y_m')):
            raise ValueError('Unmatched starts')
        r = dict(slot=i,kind=a['course'],initial_state_equal=True,
                 outcomes=[a['outcome'],b['outcome']],accepted_ticks=[a['accepted_ticks'],b['accepted_ticks']])
        for prefix,clock in [('physics','accepted_tick'),('action','episode_tick')]:
            arrays = [{k:v[d[prefix+'_slot']==i] for k,v in d.items() if k.startswith(prefix+'_')} for _,d in pair]
            times = [d[prefix+'_'+clock] for d in arrays]
            n = min(map(len,times))
            if not np.array_equal(times[0][:n],times[1][:n]):
                raise ValueError('Mismatched physical or command clocks')
            for k in flags:
                if not k.startswith(prefix+'_'):
                    continue
                old,new = [p[k][:n] for p in arrays]
                diff = (old!=new).reshape(n,-1).any(1)
                rows = np.flatnonzero(diff)
                first = None if not len(rows) else int(rows[0])
                r[k+'_first_unequal_tick'] = None if first is None else int(times[0][first])
                if k=='physics_foot_surface_load' and first is not None:
                    top = [p[first,:,:,1].sum(axis=1).tolist() for p in (old,new)]
                    r['top_load_left_right_n_at_first_difference']=top
        lanes.append(r)
    return dict(checkpoint_sha256=metas[0]['checkpoint_sha256'],receipt_paths=[str(p) for p in paths],
                receipt_sha256=[p.parent.name for p in paths],raw_sha256=[m['dataset']['sha256'] for m in metas],
                trial_seed=[m['seed'] for m in metas],outcomes=[dict(Counter(row['outcome'] for row in m['lanes'])) for m in metas],
                equal_initial_state_lanes=len(lanes),equal_duration_lanes=sum(a['accepted_ticks'][0]==a['accepted_ticks'][1] for a in lanes),
                unequal_tick_histogram={k:dict(Counter(str(l[k+'_first_unequal_tick']) for l in lanes)) for k in flags},
                lanes=lanes)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('receipts',type=Path,nargs=2)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(report(a.receipts),indent=2,allow_nan=False)+'\n')
