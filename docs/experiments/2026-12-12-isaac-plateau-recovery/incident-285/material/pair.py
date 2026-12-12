"""Compare measured reset states and matching external command requests in two frozen Isaac evaluations."""
import argparse
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_slip_history_inputs import digest


def compare(a_path, b_path):
    a, b = (json.loads(p.read_text()) for p in (a_path, b_path))
    for key in ('seed','behavior_policy_sha256','policy_mode'):
        if a[key] != b[key]:
            raise ValueError(f'Unmatched {key}')
    specs = ('slot','course','rise_m','going_m','lane_world_y_m')
    pair = list(zip(a['lanes'],b['lanes'],strict=True))
    if len(pair) != 75 or any(any(left[k]!=right[k] for k in specs) for left, right in pair):
        raise ValueError('Unmatched condition-to-slot assignment')
    initial_keys = list(pair[0][0]['initial_state'])
    equal = {name:sum(left['initial_state'][name]==right['initial_state'][name] for left,right in pair) for name in initial_keys}
    arrays=[]
    repeat=[]
    fields=('action_body_history', 'action_command', 'action_raw_action', 'action_depth_history_sha256',
            'physics_foot_pose', 'physics_foot_vel', 'physics_foot_surface_load')
    for path, record in ((a_path,a),(b_path,b)):
        data = path.parent / record['dataset']['path']
        if digest(path)!=path.parent.name or digest(data)!=record['dataset']['sha256']:
            raise ValueError('Sealed dataset digest mismatch')
        with np.load(data,allow_pickle=False) as ar:
            arrays.append(tuple(ar['action_'+k] for k in ('slot','episode_tick','requested_command')))
            trajectory={}
            for stream, clock in [('action','episode_tick'),('physics','accepted_tick')]:
                select = ar[stream+'_slot'] == 64
                trajectory[stream+'_tick'] = ar[stream+'_'+clock][select]
                for field in fields:
                    if field.startswith(stream+'_'):
                        trajectory[field] = ar[field][select]
            repeat.append(trajectory)
    matched = 0
    count = 0
    for i in range(len(pair)):
        rows = [(t[s==i],x[s==i]) for s,t,x in arrays]
        n = min(len(t) for t,_ in rows)
        if not n or not np.array_equal(rows[0][0][:n],rows[1][0][:n]):
            raise ValueError(f'Unmatched 50 Hz physical clocks for slot {i}')
        matched += int(np.array_equal(rows[0][1][:n],rows[1][1][:n]))
        count += n
    divergence={}
    for field in fields:
        common = min(len(tr[field]) for tr in repeat)
        x,y=(tr[field][:common] for tr in repeat)
        where = np.flatnonzero(np.any((x!=y).reshape((common,-1)),axis=1))
        clock = field.split('_')[0]+'_tick'
        divergence[field] = dict(first_unequal_tick=int(repeat[0][clock][where[0]]) if len(where) else None,
                                 common_samples=common)
    return dict(slot64_first_difference_recorded=divergence,archived_receipts=[str(a_path),str(b_path)],receipt_sha256=[digest(a_path),digest(b_path)],
                fixed_behavior_sha256=a['behavior_policy_sha256'],seed=a['seed'],policy=a['policy_mode'],
                total_pairs=len(pair),verified_same_course_slot_and_center=len(pair),reset_metadata_exact=a['reset_metadata']==b['reset_metadata'],
                exactly_matching_initial_arrays_by_lane=equal,
                fully_equal_initial_state_lanes=sum(left['initial_state']==right['initial_state'] for left,right in pair),
                matching_external_speed_requests_over_common_prefix_lanes=matched,action_rows_compared=count)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original',type=Path)
    parser.add_argument('successor',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=compare(args.original,args.successor)
    with args.output.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write('\n')
