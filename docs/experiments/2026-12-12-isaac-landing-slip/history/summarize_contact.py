# Author: Codex (IIC)
"""Summarize raw historical slip adjudications and verify the preserved inputs for future live replay."""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

STUDY = Path('/workspace/runs/isaac-g1-official-stair-ft-v1/slip-contact-study')

def dump(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def stats(values):
    values = list(values)
    return dict(n=len(values), min=float(np.min(values)), median=float(np.median(values)), max=float(np.max(values))) if values else dict(n=0)

def cat(post, finite):
    if post and finite:
        return 'both'
    if post:
        return 'post_only'
    if finite:
        return 'displacement_only'
    return 'neither'

def augment(case):
    path = Path(case['receipt'])
    m = json.loads(path.read_text())
    ckpt = torch.load(case['checkpoint_path'], map_location='cpu', weights_only=True)
    prog = ckpt['progress']
    assert prog['ppo_updates'] == case['original_update']
    pin = {}
    for key in ('torch_rng', 'cuda_rng'):
        state = ckpt.get(key)
        pin[key] = None if state is None else dict(nbytes=state.numpy().nbytes, sha256=sha256(state.numpy().tobytes()).hexdigest())
    exp = m['dataset']
    i = case['slot']
    side = ('left','right').index(case['foot'])
    with np.load(path.parent/exp['path']) as arc:
        ac = arc['action_slot'] == i
        cc = arc['contact_slot'] == i
        ci = arc['contact_sensor_id'][cc]
        surf = arc['contact_surface_id'][cc]
        contact = arc['contact_points'][cc]
        tick = arc['contact_accepted_tick'][cc]
        loaded = arc['physics_foot_surface_load'][arc['physics_slot']==i,side,:,1].sum(axis=1)
        material_hash = arc['action_depth_history_sha256'][ac][0].tobytes().hex()
        assert len(material_hash) == 64
    # The actual material hash is a 32-byte uint8 array in the dataset.
    case['initial_depth_history_sha256'] = material_hash
    dump(STUDY/'cases'/f"{case['rollout']:04d}.json", case)
    stair = np.flatnonzero(np.array(['tread' in name or name=='iic_landing' for name in m['surface_names']]))
    on_stair = np.isin(surf,stair) & (contact[:,0] > 0)
    onset = case['first_loaded_tick']
    # The first top load >=.1BW marks a load transition; light toe contact can precede it.
    foot_touch = tick[(ci == side) & (contact[:,0] > 0)]
    no_contact_before = sum(np.any(foot_touch==k) for k in range(max(1,onset-20),onset)) == 0
    first_stair = int(np.min(tick[on_stair])) if np.any(on_stair) else None
    phase = case['timeline']
    onset_row = next(x for x in phase if x['tick']==onset)
    pre = case['touchdown_pre_ms']
    sig = case['full_prefix_violations']
    orig = sig['old']
    window = case['old_window_path_over_9mm']
    win_cat = cat(window['post'],window['displacement'])
    old_dwell = orig['accepted_tick'] - onset + 1
    return dict(checkpoint_bytes=Path(case['checkpoint_path']).stat().st_size,receipt_bytes=path.stat().st_size,dataset_bytes=(path.parent/exp['path']).stat().st_size,rollout=case['rollout'],original_update=case['original_update'],slot=i,cohort_width=case['cohort_width'],
                seed=case['original_seed'],checkpoint=case['checkpoint_path'],checkpoint_sha256=case['checkpoint_sha256'],
                receipt=str(path),receipt_sha256=case['receipt_sha256'],dataset=str(path.parent/exp['path']),dataset_sha256=case['dataset_sha256'],
                first_body_history_sha256=case['initial_body_history_sha256'],first_depth_sha256=material_hash,
                initial_physical_state_sha256=case['initial_lane_state_sha256'],
                actor_command_sha256=case['actor_command_sequence_sha256'],operator_command_sha256=case['operator_sequence_sha256'],
                raw_sampled_actions_sha256=case['original_action_bytes_sha256'],checkpoint_rng=pin,
                evidence_file=str(STUDY/'cases'/f"{case['rollout']:04d}.json"),terminal_tick=case['accepted_ticks'],
                first_stair_raw_contact_tick=first_stair,old_qualified_steps=case['archived_support_levels'],
                old_first_implicated_foot=case['foot'],post_foot=(sig['post'] or {}).get('foot'),
                finite_foot=(sig['displacement'] or {}).get('foot'),full_class=case['category'],terminal_distance_only_class=win_cat,
                original_violation_reasons=orig['exceeded'],preload_contact_free_40ms=bool(no_contact_before),
                prior_40ms_max_top_load_n=float(loaded[max(0,onset-21):onset-1].max(initial=0)),
                first_loaded_tick=onset, old_load_span_at_trigger_ms=old_dwell*2,
                old_witness_contiguous_above_floor_ms=orig['contiguous_ticks']*2,
                first_load_surface=list(onset_row['surfaces']),first_load_n=onset_row['load_n'],
                other_foot_load_at_first_load_n=onset_row['other_n'],
                vx_2ms_before=pre['2']['velocity_xyz'][0], speed_2ms_before=pre['2']['speed'],
                vx_20ms_before=pre['20']['velocity_xyz'][0], speed_20ms_before=pre['20']['speed'],
                vx_at_first_load_post=onset_row['weighted_contact_post_velocity'][0],
                speed_at_first_load_post=onset_row['weighted_contact_speeds_m_s']['post'],
                speed_at_first_load_finite=onset_row['weighted_contact_speeds_m_s']['displacement'],
                speed_at_old_cutoff_post=phase[-1]['weighted_contact_speeds_m_s']['post'],
                speed_at_old_cutoff_finite=phase[-1]['weighted_contact_speeds_m_s']['displacement'],
                speed_floor_m_s=.06)

def group(rows):
    same = [r for r in rows if r['post_foot']==r['old_first_implicated_foot']==r['finite_foot']]
    return dict(n=len(rows),old_trigger_foot=dict(Counter(r['old_first_implicated_foot'] for r in rows)),
                first_loaded_surface=dict(Counter(','.join(r['first_load_surface']) for r in rows)),
                any_prior_stair_contact=sum(r['first_stair_raw_contact_tick'] is not None for r in rows),
                both_new_first_violation_foot_equals_old=len(same),
                original_40ms_strictly_contact_free_before_load=sum(r['preload_contact_free_40ms'] for r in rows),
                signed_forward_swing_pre_2ms=sum(r['vx_2ms_before']>0 for r in rows),
                signed_forward_at_first_load_post=sum(r['vx_at_first_load_post']>0 for r in rows),
                forward_above_6cm_s_at_first_load_post=sum(r['vx_at_first_load_post']>.06 for r in rows),
                forward_above_6cm_s_both_pre_and_loaded=sum(r['vx_2ms_before']>.06 and r['vx_at_first_load_post']>.06 for r in rows),
                pre40ms_strictly_contact_free_and_forward_both=sum(r['preload_contact_free_40ms'] and r['vx_2ms_before']>.06 and r['vx_at_first_load_post']>.06 for r in rows),
                magnitudes={k:stats(r[k] for r in rows) for k in ('old_load_span_at_trigger_ms','old_witness_contiguous_above_floor_ms','first_load_n','other_foot_load_at_first_load_n','vx_2ms_before','speed_2ms_before','vx_20ms_before','speed_20ms_before','vx_at_first_load_post','speed_at_first_load_post','speed_at_first_load_finite','speed_at_old_cutoff_post','speed_at_old_cutoff_finite')})

def main():
    import argparse
    global STUDY
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study', type=Path, default=STUDY)
    STUDY = cli.parse_args().study
    paths=sorted((STUDY/'cases').glob('????.json'))
    assert len(paths)==94
    rows=[augment(json.loads(p.read_text())) for p in paths]
    cross=Counter((r['full_class'],r['terminal_distance_only_class']) for r in rows)
    dump(STUDY/'replay-map.json', rows)
    inventory=json.loads((STUDY/'inventory.json').read_text())
    result=dict(target=dict(rise_cm=5,going_cm=26,course='up',archived_sampled_rollouts=list(range(1,266)),seed=31001),
                outcome_old=Counter(r['outcome'] for r in inventory),
                qualified_stable_levels_old=Counter(r['ascent_levels'] for r in inventory),
                old_slips_qualified_levels=Counter(r['old_qualified_steps'] for r in rows),
                checkpoint_rng_captured=sum(all(v is not None for v in r['checkpoint_rng'].values()) for r in rows),
                methods=dict(old='current contact force and point; preceding-state foot twist and lever arm',post='current force, current point, post-step twist and lever arm',displacement='current force, same material point attached to the foot tracked across the physics tick; normal-projected pose difference divided by 2ms'),
                rules='Per foot, static upper-face normal z>=0.95; top load at least 10% body weight; speed floor 0.06m/s; strict limits of 9mm continuous path, 20ms continuous duration and 13mm rolling excess path/1s. Earliest violation across either foot.',
                full_prefix=Counter(r['full_class'] for r in rows),
                distance_only_over_9mm_in_old_burst_window=Counter(r['terminal_distance_only_class'] for r in rows),
                full_vs_old_window=[dict(full_class=k[0],old_window_class=k[1],n=v) for k,v in sorted(cross.items())],
                old_original_witness_rules=Counter('+'.join(r['original_violation_reasons']) for r in rows),
                diagnostic_by_full_prefix_class={k:group([r for r in rows if r['full_class']==k]) for k in sorted(set(r['full_class'] for r in rows))},
                interpretations=['Neither means neither new method violated before the original termination; subsequent behavior is censored and may still fail.','A signed positive x velocity maps to forward along this scene, measured in world coordinates. A forward-moving foot while loaded is kinematic evidence only. Archived contacts report normal forces and a point; tangential impulses or deliberate pushing cannot be inferred.','The touchdown reference is the first >=10% bodyweight top load of the uninterrupted loading run containing the old trigger; preceding light contact is separately measured.','The single distance-only comparison integrates each new velocity on the original detector\'s contiguous witness window and has no independent burst segmentation or rolling/time rule. The full-prefix analysis re-executes all rules on both feet at every accepted tick.'],
                sample_265=next(r for r in rows if r['rollout']==265),
                replay_map=str(STUDY/'replay-map.json'),inventory=str(STUDY/'inventory.json'))
    confirmed_cases=[json.loads(p.read_text()) for p in paths]
    confirmed_cases=[c for c in confirmed_cases if c['category']=='both']
    trajectory=[]
    for elapsed in range(11):
        rows_at_tick=[t for c in confirmed_cases for t in c['timeline'] if t['tick']==c['first_loaded_tick']+elapsed]
        if rows_at_tick:
            trajectory.append(dict(milliseconds_after_first_load=2*elapsed,n_still_observed=len(rows_at_tick),
                                   n_forward_over_speed_floor=sum(t['weighted_contact_post_velocity'][0]>.06 for t in rows_at_tick),
                                   median_post_tangent_xyz_m_s=np.median([t['weighted_contact_post_velocity'] for t in rows_at_tick],axis=0).tolist(),
                                   median_normal_load_n=float(np.median([t['load_n'] for t in rows_at_tick]))))
    result['confirmed_first_load_trajectory']=trajectory
    result['force_channels_recorded'] = 'PhysX get_contact_data(dt=DT) supplied scalar normal force, world contact point, surface normal and separation. Historical archives did not record separate tangential friction impulses or horizontal ground-reaction force vectors.'
    dump(STUDY/'audit-summary.json', result)
    print('all/new/full',result['full_prefix'],'distance-only',result['distance_only_over_9mm_in_old_burst_window'],flush=True)
    print('confirmed',json.dumps(result['diagnostic_by_full_prefix_class']['both']),flush=True)

if __name__=='__main__':
    main()
