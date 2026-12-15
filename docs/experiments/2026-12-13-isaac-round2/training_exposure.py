"""Verify actual command and pose exposure, heading costs and accepted native PPO updates."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from replay_heading_costs import digest, replay
from simulation.isaaclab.stair_straight_exposure import direct_lanes


def audit(run, first, last):
    training = run / 'training'
    rows = []
    last_direct = None
    for line in (training/'progress.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row.get('event') != 'ppo_update' or not first <= row['ppo_updates'] <= last:
            continue
        number = row['ppo_updates']
        identity = row['command_experiment']
        direct = np.array(identity['straight_operator']['gate_free_lanes'],dtype=bool)
        assert np.array_equal(direct, direct_lanes(identity['seed'], number, 75))
        if number%2==1 and last_direct is not None:
            assert np.array_equal(direct,~last_direct)
        last_direct = direct
        receipt = training/'partial-traces'/row['episode_archive']['receipt_path']
        doc = json.loads(receipt.read_bytes())
        assert digest(receipt) == row['episode_archive']['receipt_sha256'] == receipt.parent.name
        raw = receipt.parent / doc['dataset']['path']
        costs = replay(receipt)
        poses = np.array([l['initial_state']['torso_pose'] for l in doc['lanes']],dtype=float)
        center = np.array([l['lane_world_y_m'] for l in doc['lanes']])
        w,x,y,z = poses[:, 3:].T
        yaw = np.arctan2(2*(w*z+x*y),w*w+x*x-y*y-z*z)
        offset = poses[:,1]-center
        expected = row['domain_randomization']['samples']
        np.testing.assert_allclose(yaw,[s['yaw_rad'] for s in expected],atol=5.e-5,rtol=0.)
        np.testing.assert_allclose(offset,[s['y_m'] for s in expected],atol=5.e-5,rtol=0.)
        with np.load(raw,allow_pickle=False) as a:
            lane=a['action_slot']
            commands=a['action_command']
            assert np.all(commands[direct[lane],1:]==0.)
            charged = a['action_reward_terms'].sum(axis=0)
        for name,value in costs['signed_costs_summed_across_lanes']['v2'].items():
            np.testing.assert_allclose(charged[doc['reward_names'].index(name)],value,rtol=1.e-6,atol=1.e-5)
        groups={}
        for label,mask in [('unguided',direct),('gated',~direct)]:
            signs = 2*(yaw[mask]>0).astype(int)+(offset[mask]>0)
            quadrants = np.bincount(signs,minlength=4)
            assert max(quadrants)-min(quadrants)<=1
            groups[label]=dict(lanes=int(mask.sum()),quadrants_yaw_y_minusminus_minusplus_plusminus_plusplus=quadrants.tolist(),
                max_abs_y_m=float(np.abs(offset[mask]).max()),max_abs_yaw_deg=float(np.rad2deg(np.abs(yaw[mask])).max()),
                commanded_lateral_or_turn=int((commands[mask[lane],1:]!=0.).any(axis=1).sum()),
                command_rows=int(mask[lane].sum()),sampled_outcomes=dict(Counter(l['outcome'] for l in doc['lanes'] if mask[l['slot']])))
        metrics = {k:row[k] for k in ('optimizer_steps','optimizer_steps_this_update','learning_rate','next_learning_rate',
            'accepted_log_std_lr','next_log_std_lr','critic_lr','value_loss','post_update_exact_kl','mean_action_std',
            'mean_slot_return','critic_feature_width','symmetry_evaluated_rows','symmetry_raw_mse','symmetry_normalized_mse')}
        rows.append(dict(ppo_update=number,metrics=metrics,groups=groups,receipt=str(receipt),seed=identity['seed'],
            raw_sha256=doc['dataset']['sha256'],signed_v2_heading_costs=costs['signed_costs_summed_across_lanes']['v2'],
            integrated_command_ticks=costs['issued_command_ticks'],exposure_mask=direct.tolist()))
    assert [r['ppo_update'] for r in rows] == list(range(first,last+1))
    return dict(run=str(run),updates=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('first',type=int)
    p.add_argument('last',type=int)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.write_text(json.dumps(audit(args.run,args.first,args.last),indent=2,allow_nan=False)+'\n')
