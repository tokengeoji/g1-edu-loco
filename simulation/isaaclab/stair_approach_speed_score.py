# Author: Codex (IIC)
"""Audit paired Isaac speed interventions using sealed action, contact, and physics streams."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from statistics import median

import numpy as np

from simulation.isaaclab.stair_contacts import FOOT_NAMES
from simulation.isaaclab.stair_course import HEIGHTS_M, KINDS, TRAIN_GOINGS_M
from simulation.isaaclab.stair_actor_observation_audit import rebuild
from simulation.isaaclab.stair_episode_archive import file_sha256, restore_depth_history
from simulation.isaaclab.stair_first_contact import classify_first_contact
from simulation.isaaclab.stair_safe_step_archive import first_support_timing, point_in_foot_frame, rotate
from simulation.isaaclab.stair_slip import SAFE_GAIT_RULE_ID
from simulation.isaaclab.stair_slip_replay import replay_loads, verify_safe_archive
from simulation.isaaclab.stair_vision_metrics import first_crossing

DT = .002
SPEEDS = (.25, .35, .50)
PPO220_SHA = '2427c059f513fdf92cd67cd01dfbf8249a8e1bc7ff3e372d0f8e9e3327bb516b'
ACTOR_SHA = 'c2d18e1f8b1c1d34842f3fafd634a7501a053226674d078251849038e61396f6'


def require(check, message):
    if not check:
        raise ValueError(message)


def hash_json(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def stream(raw, prefix, fields):
    return {key: raw[prefix + '_' + key] for key in fields.split()}


def select(data, slot):
    mask = data['slot'] == slot
    return {k: a[mask] for k, a in data.items() if k != 'slot'}


def precontact_summary(first, p):
    if first is None:
        return None
    before = (p['accepted_tick'] >= first - 50) & (p['accepted_tick'] < first)
    require(before.sum() == 50, 'Incomplete 100 ms velocity window strictly before contact')
    return float(np.mean(p['torso_vel'][before, 0], dtype=np.float64))


def commands(a, speed, lane, first, stop_tick):
    ticks = a['episode_tick']
    expected = np.zeros_like(a['command'])
    expected[(ticks >= 500) & (ticks < stop_tick), 0] = speed
    # The second forward burst and the intervening 2 s stop stay matched across arms.
    expected[(ticks >= stop_tick + 1000) & (ticks < stop_tick + 3200), 0] = .5
    require(np.array_equal(ticks, 10*np.arange(lane['policy_steps'])), 'Missing policy ticks')
    require(np.array_equal(a['command'], expected), 'Archived command differs from intervention')
    require(np.array_equal(a['body_history'][:,69:72], expected), 'Actor did not receive expected command')
    require(np.array_equal(a['raw_action'], a['behavior_mean']), 'Sampled policy action in fixed-model comparison')
    require(a['accepted_tick'][-1] == lane['accepted_ticks'] and a['terminal_cause'][-1] == lane['outcome']
            and not np.any(a['terminal_cause'][:-1] != ''), 'Terminal action inconsistent')
    if first is None:
        return None
    idx, = np.flatnonzero((ticks < first) & (first <= a['accepted_tick']))
    return float(expected[idx, 0])


def terminal_witness(lane, p, toes, first):
    guard = lane['support'].get('forbidden_contact')
    fields = dict(impact_link=None, impact_surface=None, impact_x_in_foot_m=None, impact_region=None,
                  impact_face_normal_x=None, impact_face_normal_z=None, toe_precontact_minus_edge_z_m=None,
                  toe_clearance_at_first_edge_m=None)
    if not guard:
        return fields
    fields.update(impact_link=guard['link'], impact_surface=guard['surface'], impact_face_normal_x=guard['normal_w'][0],
                  impact_face_normal_z=guard['normal_w'][2])
    if guard['link'] not in FOOT_NAMES:
        return fields
    side = FOOT_NAMES.index(guard['link'])
    pose = p['foot_pose'][:, side]
    x = float(point_in_foot_frame(guard['point_w'], pose[-1])[0])
    region = 'heel' if x < -.04 else 'toe' if x > .11 else 'sole_between'
    fields.update(impact_x_in_foot_m=x, impact_region=region)
    if first == guard['accepted_tick']:
        angle = pose[:-1, 3:]
        points = pose[:-1,:3] + rotate(angle, toes[side])
        geom = lane['course_geometry']['geometry']
        edge_z = geom['upper_z_m'] if lane['course'] == 'down' else lane['rise_m']
        fields['toe_precontact_minus_edge_z_m'] = float(points[-1,2] - edge_z)
        fields['toe_clearance_at_first_edge_m'] = first_crossing(points[:,0], points[:,2]-edge_z, geom['start_x_m'])
    return fields


def replay_actor(model, action, frames):
    import torch

    observed = ('observed_angular', 'observed_gravity', 'command', 'observed_q_rel', 'observed_dq')
    body = rebuild([action[key] for key in observed], action['raw_action'], (.25, 1., 1., 1., .05, 1.))
    require(np.array_equal(body, action['body_history']), 'Recorded robot observations differ from actor inputs')
    images = restore_depth_history(action, {'depth_' + k:v for k,v in frames.items()})
    error = 0.
    with torch.inference_mode():
        for start in range(0,len(body),64):
            batch = slice(start,start+64)
            mean = model(torch.from_numpy(body[batch]), torch.from_numpy(images[batch])).numpy()
            error = max(error, float(np.max(np.abs(mean - action['behavior_mean'][batch]))))
    require(error <= 1.e-4, 'Recomputed frozen PPO 220 action exceeds the verified tolerance')
    return error


def supported_toe_crossing(lane, physics, toes, support):
    if support['tick'] is None:
        return None
    geometry = lane['course_geometry']['geometry']
    edge_z = geometry['upper_z_m'] if lane['course'] == 'down' else lane['rise_m']
    observed = physics['accepted_tick'] <= support['tick']
    clearances = []
    for label in support['feet']:
        foot = ('left','right').index(label)
        pose = physics['foot_pose'][observed, foot]
        landmark = pose[:,:3] + rotate(pose[:,3:], toes[foot])
        clearance = first_crossing(landmark[:,0], landmark[:,2] - edge_z, geometry['start_x_m'])
        if clearance is not None:
            clearances.append(clearance)
    return max(clearances, default=None)


def grade(receipt, speed, toes, stop_tick):
    m = json.loads(receipt.read_text())
    require(receipt.parent.name == file_sha256(receipt), 'Receipt does not match its content address')
    path = receipt.parent / m['dataset']['path']
    require(m['archive_kind'] == 'all_started_episodes' and m['status'] == 'recorded' and m['seed'] == 31001
            and m['physics_dt_s'] == DT and m['gait_rule_id'] == SAFE_GAIT_RULE_ID and m['policy_mode'] == 'student_mean'
            and m['checkpoint_sha256'] == PPO220_SHA and m['behavior_policy_sha256'] == ACTOR_SHA,
            'Wrong model, seed, clock, or safety protocol')
    require(file_sha256(Path(m['checkpoint_path'])) == PPO220_SHA and file_sha256(path) == m['dataset']['sha256'],
            'Checkpoint or raw trajectory digest mismatch')
    require(len(m['lanes']) == 75 and tuple(m['terrain_sensor_links'][:2]) == FOOT_NAMES, 'Unexpected panel/sensors')
    import torch
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    torch.set_num_threads(1)
    weights = torch.load(m['checkpoint_path'], map_location='cpu', weights_only=True)
    require(weights['progress']['ppo_updates'] == 220, 'Checkpoint iteration mismatch')
    model = StairMeanPolicy().eval()
    model.load_state_dict(weights['mean_policy'], strict=True)
    max_error = 0.
    with np.load(path, allow_pickle=False) as raw:
        d = stream(raw, 'depth', 'slot frame_id exposure_tick processed')
        a = stream(raw, 'action', 'slot episode_tick accepted_tick body_history command depth_history_sha256 raw_action behavior_mean terminal_cause observed_angular observed_gravity observed_q_rel observed_dq depth_history_frame_ids depth_history_frame_ticks')
        p = stream(raw, 'physics', 'slot accepted_tick torso_vel torso_pose foot_pose foot_surface_load')
        c = stream(raw, 'contact', 'slot accepted_tick sensor_id surface_id points')
    surfaces, links = m['surface_names'], m['terrain_sensor_links']
    cases, fingerprints = [], []
    for slot, lane in enumerate(m['lanes']):
        require(lane['slot'] == slot, 'Slot index mismatch')
        ac, pc, cc = (select(group, slot) for group in (a,p,c))
        max_error = max(max_error, replay_actor(model, ac, select(d,slot)))
        geometry = lane['course_geometry']
        fg = geometry['geometry']
        require(fg['width_m'] == 1.30 and fg['step_count'] == 4 and fg['start_x_m'] == .85
                and geometry['finish_hold_s'] == 1 and geometry['horizon_s'] >= stop_tick*DT
                and lane['gait_rule_id'] == SAFE_GAIT_RULE_ID, 'Unmatched geometry, horizon or completion rule')
        fingerprint = [lane['initial_state'], fg, geometry['collider_geometry'], geometry['reward_weights'],
                       geometry['loaded_slip_criteria'], geometry['horizon_s'],
                       ac['body_history'][0].tolist(), ac['depth_history_sha256'][0].tolist()]
        fingerprints.append(hash_json(fingerprint))
        contact = classify_first_contact(lane, surfaces, links, cc['accepted_tick'], cc['sensor_id'],
                                         cc['surface_id'], cc['points'])
        first = contact['first_stair_contact_tick']
        cmd = commands(ac, speed, lane, first, stop_tick)
        end = lane['accepted_ticks']
        loads = pc['foot_surface_load']
        ticks = pc['accepted_tick']
        support = first_support_timing(lane, ticks, loads[:,:,surfaces.index('iic_tread_1')], DT)
        slip = replay_loads(ticks, loads, lane['support']['support_threshold_n'], end)
        original = lane['support'].get('slip_violation')
        witness = slip['slip_violation']
        require((witness is None) == (original is None) and (not witness or
                (witness['accepted_tick'], witness['foot']) == (original['accepted_tick'], original['foot'])),
                'Loaded-slip replay witness differs')
        require(lane['outcome'] != 'loaded_foot_slip' or (witness and witness['accepted_tick'] == end),
                'Missing terminal slip witness')
        clear = bool(support['tick'] is not None and not contact['first_stair_contact_later_treads_only'])
        supported_clearance = supported_toe_crossing(lane, pc, toes, support)
        cases.append(dict(speed_m_s=speed, slot=slot, course=lane['course'], rise_m=lane['rise_m'], going_m=lane['going_m'],
                          first_stair_tick=first, first_stair_s=first*DT if first else None, first_stair_observed=first is not None,
                          first_stair_surfaces='|'.join(contact['first_stair_surfaces']),
                          first_collision=bool(contact['collision_on_first_stair_contact']),
                          late_tread_first=bool(contact['first_stair_contact_later_treads_only']),
                          first_contact_command_m_s=cmd, precontact_100ms_vx_m_s=precontact_summary(first,pc),
                          first_ordered_support_tick=support['tick'], first_support_foot='|'.join(support['feet']),
                          stable_first_support=clear, supported_foot_toe_edge_clearance_m=supported_clearance,
                          toe_clear_stable_first_support=bool(clear and supported_clearance is not None and supported_clearance>0),
                          safe_complete=lane['outcome'] == 'complete',
                          outcome=lane['outcome'], terminal_tick=end, slip_tick=witness['accepted_tick'] if witness else None,
                          slip_foot=witness['foot'] if witness else None,
                          slip_trigger='|'.join(witness['exceeded']) if witness else None,
                          slip_top_load_n=witness['top_load_n'] if witness else None,
                          slip_speed_m_s=witness['speed_m_s'] if witness else None,
                          slip_contiguous_path_m=witness['contiguous_path_m'] if witness else None,
                          slip_contiguous_s=witness['contiguous_ticks']*DT if witness else None,
                          slip_window_excess_m=witness['rolling_excess_path_m'] if witness else None,
                          slip_before_contact=bool(witness and
                          (first is None or witness['accepted_tick'] < first)), reward=lane['reward'],
                          initial_torso_to_edge_m=fg['start_x_m'] - lane['initial_state']['torso_pose'][0],
                          max_forward_before_first_stop_m=float(pc['torso_pose'][ticks<=stop_tick,0].max()
                                                             - lane['initial_state']['torso_pose'][0]),
                          **terminal_witness(lane,pc,toes,first)))
    verify_safe_archive(receipt, m)
    require({(r['course'],r['rise_m'],r['going_m']) for r in cases} == set(product(KINDS,HEIGHTS_M,TRAIN_GOINGS_M)),
            'Missing or repeated course cells')
    meta = dict(receipt=str(receipt), receipt_sha256=file_sha256(receipt), dataset_sha256=m['dataset']['sha256'],
                max_abs_29_joint_action_replay_error=max_error, policy_steps=len(a['slot']), accepted_steps=len(p['slot']), matched_initial_conditions_sha256=hash_json(fingerprints),
                first_burst_s=[1,stop_tick*DT], horizon_s=sorted({l['course_geometry']['horizon_s'] for l in m['lanes']}))
    return cases, meta, fingerprints


def stats(rows):
    count = lambda key: sum(bool(r[key]) for r in rows)
    vx = [r['precontact_100ms_vx_m_s'] for r in rows if r['first_stair_observed']]
    times = [r['first_stair_s'] for r in rows if r['first_stair_observed']]
    n, exposed, hits = len(rows), count('first_stair_observed'), count('first_collision')
    vx_hit = [r['precontact_100ms_vx_m_s'] for r in rows if r['first_collision']]
    vx_clear = [r['precontact_100ms_vx_m_s'] for r in rows if r['first_stair_observed'] and not r['first_collision']]
    return dict(attempts=n, observed_first_stair=exposed, first_collisions=hits,
                collision_per_attempt=hits/n, collision_per_observed=hits/exposed if exposed else None,
                stable_first_support=count('stable_first_support'), toe_clear_stable_first_support=count('toe_clear_stable_first_support'),
                safe_complete=count('safe_complete'),
                any_loaded_slip=sum(r['slip_tick'] is not None for r in rows), loaded_slip_precontact=count('slip_before_contact'),
                precontact_slip_triggers=dict(Counter(r['slip_trigger'] for r in rows if r['slip_before_contact'])),
                precontact_slip_feet=dict(Counter(r['slip_foot'] for r in rows if r['slip_before_contact'])),
                first_contact_s_range=[min(times),max(times)] if times else None,
                median_actual_precontact_vx_m_s=median(vx) if vx else None,
                median_precontact_vx_first_collision_m_s=median(vx_hit) if vx_hit else None,
                median_precontact_vx_no_first_collision_m_s=median(vx_clear) if vx_clear else None,
                median_return=median(r['reward'] for r in rows), outcomes=dict(Counter(r['outcome'] for r in rows)),
                first_impact_regions=dict(Counter(r['impact_region'] or 'nonfoot' for r in rows if r['first_collision'])))


def compare(slow, fast):
    require(all(a['slot']==b['slot'] for a,b in zip(slow,fast,strict=True)), 'Unpaired slots')
    common = [(a,b) for a,b in zip(slow,fast) if a['first_stair_observed'] and b['first_stair_observed']]
    return dict(slower=slow[0]['speed_m_s'], faster=fast[0]['speed_m_s'], paired_exposed=len(common),
                among_paired_exposed_collision_both=sum(a['first_collision'] and b['first_collision'] for a,b in common),
                among_paired_exposed_collision_faster_only=sum(not a['first_collision'] and b['first_collision'] for a,b in common),
                among_paired_exposed_collision_slower_only=sum(a['first_collision'] and not b['first_collision'] for a,b in common),
                stable_support_gained=sum(a['stable_first_support'] and not b['stable_first_support'] for a,b in zip(slow,fast)),
                stable_support_lost=sum(not a['stable_first_support'] and b['stable_first_support'] for a,b in zip(slow,fast)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--toe-manifest', type=Path, required=True)
    parser.add_argument('--first-stop-tick', type=int, default=2950)
    args = parser.parse_args()
    toes = np.array(json.loads(args.toe_manifest.read_text())['toe_landmarks_foot_local_m'])
    cases, arms = {}, {}
    fingerprints = None
    for speed in SPEEDS:
        arm = args.run / f'speed-{round(speed*100):03d}'
        receipt, = arm.glob('partial-traces/all-rollouts/*/receipt.json')
        rows, source, new = grade(receipt, speed, toes, args.first_stop_tick)
        require(fingerprints is None or fingerprints == new, 'Physical reset, initial observations, or course configuration differs')
        fingerprints = new
        cases[speed] = rows
        arms[f'{speed:.2f}'] = dict(source=source, overall=stats(rows),
            by_course={k:stats([r for r in rows if r['course'] == k]) for k in KINDS},
            by_height={str(h):stats([r for r in rows if r['rise_m'] == h]) for h in HEIGHTS_M},
            noncontact_at_end_first_burst=sum((r['first_stair_tick'] or np.inf)>args.first_stop_tick
                                              and r['terminal_tick']>=args.first_stop_tick for r in rows))
    args.output.mkdir(parents=True,exist_ok=True)
    out = args.output/'conditions.csv'
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=cases[SPEEDS[0]][0],lineterminator='\n')
        writer.writeheader()
        for rows in cases.values():
            writer.writerows(rows)
    result = dict(checkpoint_sha256=PPO220_SHA, behavior_mean_sha256=ACTOR_SHA, seed=31001,
                  terminal_rule=SAFE_GAIT_RULE_ID, physics_dt_s=DT, policy_input_and_fixed_mean_replayed=True,
                  note='All recorded raw actions equal their behavior means, all actor command channels checked. '
                       'First encounter includes positive tread force or descending departure lip impact. '
                       'First tread support is 20 same-foot physics ticks, 10% body weight, weighted slip speed <= 0.20 m/s. '
                       'A prior skip of the first tread is excluded. Toe clearance requires the same supporting foot landmark to have '
                       'crossed the actual upper edge above its height by the first support tick. An existing slip violation remains a failure. '
                       'Toe/heel are contact location estimates relative to ankle-link x (>0.11m or <-0.04m respectively).',
                  toe_landmarks_foot_local_m=toes.tolist(), toe_manifest_sha256=file_sha256(args.toe_manifest),
                  conditions_sha256=file_sha256(out), arms=arms,
                  matched_comparisons=[compare(cases[a],cases[b]) for a,b in combinations(SPEEDS,2)])
    (args.output/'speed-comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
