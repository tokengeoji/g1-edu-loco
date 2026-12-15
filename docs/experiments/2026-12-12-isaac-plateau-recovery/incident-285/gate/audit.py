"""Compare original and restarted 285 entry trajectories from sealed Isaac recordings."""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import runpy

import numpy as np

from simulation.isaaclab.stair_contact_motion import MATERIAL
from simulation.isaaclab.stair_entry_readiness import _rotate
from simulation.isaaclab.stair_entry_recovery_panel import compare, digest, score


MATERIAL_AUDIT = Path(__file__).resolve().parents[2] / 'ppo' / 'paired-downhill.py'


def audit(receipt):
    manifest = json.loads(receipt.read_bytes())
    datafile = receipt.parent / manifest['dataset']['path']
    assert digest(datafile) == manifest['dataset']['sha256']
    report = score(receipt)
    with np.load(datafile, allow_pickle=False) as z:
        keys = ('action_slot', 'action_episode_tick', 'action_entry_reason', 'action_command',
                'action_entry_swing_foot', 'physics_slot', 'physics_accepted_tick',
                'physics_foot_surface_load', 'physics_foot_pose')
        d = {k: z[k] for k in keys}
    counts = Counter()
    for lane, record in zip(manifest['lanes'], report['lanes'], strict=True):
        slot = lane['slot']
        acts = d['action_slot'] == slot
        phys = d['physics_slot'] == slot
        clock = d['action_episode_tick'][acts]
        reasons = d['action_entry_reason'][acts]
        sides = d['action_entry_swing_foot'][acts]
        force = d['physics_foot_surface_load'][phys][:, :, :, 1].sum(axis=2)
        limit = lane['support']['support_threshold_n']
        assert np.array_equal(d['physics_accepted_tick'][phys], np.arange(1, 1+len(force)))
        for reason in ('low_toe_at_lip', 'planted_toe_restart'):
            indices = np.flatnonzero(reasons == reason.encode())
            if not len(indices):
                continue
            tick, side = clock[indices], sides[indices]
            assert np.all(tick > 0) and np.isin(side, [0, 1]).all()
            load = force[tick-1, side]
            other = force[tick-1, 1-side]
            both = (load >= limit) & (other >= limit)
            commands = d['action_command'][acts][indices, 0]
            if reason == 'low_toe_at_lip':
                assert np.all(commands == 0.)
            else:
                assert np.all((commands > 0.) & (commands <= np.float32(.18)))
                assert tick[-1] - tick[0] < 120
            poses = d['physics_foot_pose'][phys][tick-1, side]
            toe = poses[:, :3] + _rotate(poses[:, 3:], np.array([.145, 0., -.028]))
            lip = lane['course_geometry']['geometry']['start_x_m']
            stats = dict(decisions=len(indices), selected_foot_loaded=int((load >= limit).sum()),
                         both_loaded=int(both.sum()), first_tick=int(tick[0]), last_tick=int(tick[-1]),
                         first_foot=('left', 'right')[side[0]], first_load_n=float(load[0]),
                         selected_foot_median_load_n=float(np.median(load)),
                         median_signed_actual_toe_distance_behind_lip_m=float(np.median(lip-toe[:, 0])),
                         longest_consecutive_decisions=max(len(list(g)) for _, g in groupby(enumerate(indices), lambda x: int(x[1]-x[0]))))
            record[reason] = stats
            for k in ('decisions', 'selected_foot_loaded', 'both_loaded'):
                counts[reason+'_'+k] += stats[k]
            counts[reason+'_lanes'] += 1
    witness = runpy.run_path(str(MATERIAL_AUDIT))
    eligible = [l['slot'] for l in manifest['lanes'] if l['success']]
    validated, raw = witness['load_selected'](report, eligible)
    material = {}
    for slot in eligible:
        lane = validated['lanes'][slot]
        m = witness['loaded_witness'](raw[slot], validated, lane['accepted_ticks'])[MATERIAL]
        material[slot] = {key: m[key] for key in ('first_violation', 'max_burst_mm', 'max_duration_ms', 'max_window_mm')}
    result = {k:report[k] for k in ('mode', 'checkpoint_sha256', 'seed', 'receipt', 'receipt_sha256', 'dataset_sha256', 'overall','by_course')}
    result.update(mean_episode_return=float(np.mean([lane['reward'] for lane in manifest['lanes']])),
                  gate_observations=dict(counts), material_replay_on_canonical_completions=material,
                  verified_safe=sum(v['first_violation'] is None for v in material.values()),
                  lanes=[{k:row[k] for k in ('slot','course','rise_m','going_m','outcome','reached','first_collision','first_stable','safe','time_s','low_toe_at_lip','planted_toe_restart') if k in row} for row in report['lanes']])
    return result


def first_restart_comparison(base_receipt, trial_receipt):
    values = []
    for path in (base_receipt, trial_receipt):
        manifest = json.loads(path.read_bytes())
        with np.load(path.parent / manifest['dataset']['path']) as z:
            keys = ('action_slot', 'action_episode_tick', 'action_entry_reason', 'action_command',
                    'action_raw_action', 'action_depth_history_sha256', 'physics_slot', 'physics_q', 'physics_torso_pose', 'physics_foot_pose')
            values.append({k:z[k] for k in keys})
    old, new = values
    result = []
    for slot in range(75):
        masks = [v['action_slot'] == slot for v in values]
        reasons = new['action_entry_reason'][masks[1]]
        changed = np.flatnonzero(reasons == b'planted_toe_restart')
        if not len(changed):
            continue
        index = int(changed[0])
        tick = int(new['action_episode_tick'][masks[1]][index]); assert tick > 0
        row = dict(slot=slot, tick=tick, elapsed_s=.002*tick,
                   decisions_with_restart=len(changed), control_reached_same_tick=bool(index < masks[0].sum()))
        if row['control_reached_same_tick']:
            assert int(old['action_episode_tick'][masks[0]][index]) == tick
            row['control_reason'] = old['action_entry_reason'][masks[0]][index].decode()
            row['control_vx'] = float(old['action_command'][masks[0]][index, 0])
            row['restart_vx'] = float(new['action_command'][masks[1]][index, 0])
            for name in ('action_raw_action','action_command','action_depth_history_sha256'):
                prev,after = (v[name][mask][:index] for v,mask in zip(values,masks,strict=True))
                row[name+'_identical_before_restart'] = np.array_equal(prev,after)
            for name in ('physics_q','physics_torso_pose'):
                prev,after = (v[name][v['physics_slot']==slot][:tick] for v in values)
                row[name+'_max_abs_through_command'] = float(np.max(abs(prev-after)))
            # Compare the 0.5 s of measured motion after the first new command.
            for arm, v in zip(('control','restart'), values, strict=True):
                local = v['physics_slot'] == slot
                leg = v['physics_foot_pose'][local][tick-1:tick+250]
                torso = v['physics_torso_pose'][local][tick-1:tick+250]
                toe = leg[:,:,:3] + _rotate(leg[:,:,3:], np.array([.145,0.,-.028]))
                heel = leg[:,:,:3] + _rotate(leg[:,:,3:], np.array([-.050,0.,-.035]))
                height = np.minimum(toe[:,:,2]-.005,heel[:,:,2]); delta = height-height[0]
                row[arm+'_following_motion'] = dict(interval_s=(len(leg)-1)*.002,
                         torso_forward_delta_m=float(torso[-1,0]-torso[0,0]),
                         max_lift_m_per_foot=delta.max(axis=0).tolist())
        result.append(row)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--other', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = audit(args.receipt)
    if args.other:
        out['pair'] = compare(args.other, args.receipt)
        out['first_restart_comparison'] = first_restart_comparison(args.other, args.receipt)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
