# Author: Codex (IIC)
"""Score the sealed 75-course fixed-policy evaluations after the matched touchdown PPO update."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from simulation.isaaclab.stair_contact_motion import MATERIAL, RULE_IDS
from simulation.isaaclab.stair_entry_evaluation_score import grade
from simulation.isaaclab.stair_landing_speed_trial import SPEC, touchdown_events
from simulation.isaaclab.stair_slip_finish_points import verify_panel
from simulation.isaaclab.stair_train import file_digest, replace_json
from simulation.isaaclab.stair_verification import actor_digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def center(values):
    values = list(values)
    return float(median(values)) if values else None


def verify_update(study):
    matched = json.loads((study / 'matched-ppo.json').read_text())
    collection = json.loads((study / 'collection.json').read_text())
    require(matched['protocol'] == collection['protocol'] == SPEC, 'Mismatched touchdown protocol')
    require(matched['episodes'] == 75 and matched['seed'] == collection['seed'], 'Wrong collection size or seed')
    require(matched['parent_sha256'] == collection['parent_sha256'], 'Different parent checkpoints')
    for key, match_key in [('receipt', 'physical_receipt_sha256'), ('batch', 'batch_sha256')]:
        require(file_digest(Path(collection[key])) == collection[f'{key}_sha256'] == matched[match_key],
                f'Changed sealed common {key}')
    require(matched['penalized_actions'] > 0 and matched['reward_delta'] < 0, 'Treatment had no reward delta')
    require(matched['treatment']['actor_sha256'] != matched['control']['actor_sha256'], 'Arms share actor weights')
    origin = json.loads(Path(collection['receipt']).read_text())
    parent = Path(origin['checkpoint_path'])
    require(file_digest(parent) == matched['parent_sha256'], 'Incorrect common source weight')
    parent_weights = torch.load(parent, map_location='cpu', weights_only=True)
    parent_state = parent_weights['progress']
    parameter_changes = {}
    equal_budgets = []
    for arm in ('control', 'treatment'):
        spec = matched[arm]
        child = Path(spec['path'])
        require(file_digest(child) == spec['sha256'], 'Updated checkpoint hash mismatch')
        state = torch.load(child, map_location='cpu', weights_only=True)
        require(state['experiment_arm'] == arm and state['parent_sha256'] == matched['parent_sha256']
                and actor_digest(state['mean_policy']) == spec['actor_sha256'], 'Wrong arm, parent, or actor bytes')
        changes = {}
        for name, key, prefix in (('actor', 'mean_policy', 'actor.'), ('depth_encoder', 'mean_policy', 'encoder.'),
                                  ('critic', 'critic', ''), ('log_std', 'log_std', None)):
            if prefix is None:
                pairs = [(state[key], parent_weights[key])]
            else:
                pairs = [(value, parent_weights[key][param]) for param,value in state[key].items()
                         if param.startswith(prefix)]
            require(len(pairs) > 0, f'No source parameters matched {name}')
            changes[name] = dict(total=len(pairs), changed=sum(not torch.equal(a,b) for a,b in pairs),
                                 max_abs_delta=max(float((a-b).abs().max()) for a,b in pairs))
        parameter_changes[arm] = changes
        progress = state['progress']
        budget = (progress['ppo_updates'] - parent_state['ppo_updates'],
                  progress['optimizer_steps'] - parent_state['optimizer_steps'],
                  progress['transitions'] - parent_state['transitions'])
        require(budget[0] == 1 and budget[1] == spec['stats']['optimizer_steps'] > 0
                and budget[2] == matched['transitions'] > 0, 'Wrong update budget')
        equal_budgets.append(budget)
    require(equal_budgets[0] == equal_budgets[1], 'Unequal training budgets')
    matched['parameter_changes_from_parent'] = parameter_changes
    return matched, equal_budgets[0]


def score_panel(directory, expected_sha, update, seed):
    cells, source = grade(directory, fingerprint_actions=True)
    require(source['checkpoint_sha256'] == expected_sha and source['update'] == update
            and source['seed'] == seed and source['rollout'] == 0
            and source['arm'] == 'random-speed-entry-v3', 'Unexpected frozen panel')
    receipt = Path(source['receipt'])
    meta = json.loads(receipt.read_text())
    require(len(cells) == 75 and len(meta['lanes']) == 75, 'Incomplete frozen panel')
    events = defaultdict(list)
    for event in touchdown_events(receipt):
        events[event['slot']].append(event)
    path = receipt.parent / meta['dataset']['path']
    with np.load(path, allow_pickle=False) as raw:
        slots = raw['physics_slot']
        loads = raw['physics_foot_surface_load']
    for cell, lane in zip(cells, meta['lanes'], strict=True):
        slot = cell['slot']
        require(lane['slot'] == slot and lane['support']['outcome'] == cell['outcome']
                and lane['support']['slip_rule_id'] == RULE_IDS[MATERIAL],
                'Invalid physical lane or slip estimator')
        up, down = lane['support']['ascent_levels'], lane['support']['descent_levels']
        kind = cell['course']
        crossed_upper = lane['support']['upper_crossed_s'] is not None
        all_required = ((kind == 'down' or up == 4) and (kind == 'up' or down == 4)
                        and (kind != 'continuous' or crossed_upper))
        cell.update(ordered_ascent=up, ordered_descent=down, crossed_upper=crossed_upper, all_required_steps=all_required,
                    finish_hold_s=lane['support']['bilateral_stop_contact_s'])
        require(not cell['safe_complete'] or (all_required and
                cell['finish_hold_s'] >= lane['course_geometry']['finish_hold_s'] - 1e-8),
                'Recorded finish without all steps and bilateral hold')
        lane_loads = loads[slots == slot]
        touchdowns = []
        for event in sorted(events[slot], key=lambda v: (v['tick'], v['foot'])):
            surfaces = lane_loads[event['tick']-1, event['foot']]
            active = np.flatnonzero(surfaces[:, 1] > 0)
            normal_load = float(surfaces[:, 1].sum())
            weighted_speed = float(surfaces[:, 2].sum())
            require(np.isclose(normal_load, event['normal_load_n'], rtol=1e-6),
                    'Reload event crosses two lane clocks')
            touchdowns.append(dict(**event, surfaces=[meta['surface_names'][k] for k in active],
                                   material_contact_m_s=weighted_speed/normal_load))
        cell['touchdowns'] = touchdowns
        cell['first_tread_reload'] = next((e for e in touchdowns if 'iic_tread_1' in e['surfaces']), None)
    provenance = {k:source[k] for k in ('seed', 'rollout', 'update', 'checkpoint_sha256', 'actor_sha256',
                                         'receipt', 'receipt_sha256', 'dataset_sha256')}
    finish, prefixes = verify_panel(directory / 'verified.json', MATERIAL)
    expected_finish = {cell['slot'] for cell in cells if cell['safe_complete']}
    require(finish['raw_sha256'] == prefixes['raw_sha256'] == source['dataset_sha256']
            and prefixes['total'] == len(cells)
            and {row['slot'] for row in finish['completed']} == expected_finish,
            'Independent force and material-point analysis disagrees with frozen panel')
    provenance['raw_safety'] = dict(verified_prefixes=prefixes['total'],
            loaded_slip_failures=prefixes['native_slip_failures'], finish_slots=sorted(expected_finish),
            independently_confirmed=finish['independently_confirmed'],
            finish_evidence=finish['completed'], raw=finish['raw'], sha256=finish['raw_sha256'])
    return cells, provenance


def aggregate(rows):
    reached = [r for r in rows if r['first_stair_observed']]
    first = [r['first_tread_reload'] for r in rows if r['first_tread_reload']]
    events = [e for r in rows for e in r['touchdowns']]
    hits = sum(r['first_collision'] for r in rows)
    return dict(attempts=len(rows), first_stair_reached=len(reached), first_contact_collisions=hits,
                first_collision_per_attempt=hits/len(rows),
                first_collision_per_reached=hits/len(reached) if reached else None,
                safe_complete=sum(r['safe_complete'] for r in rows),
                safe_fraction=sum(r['safe_complete'] for r in rows)/len(rows),
                stable_first=sum(r['stable_first_support'] for r in rows),
                all_required_steps=sum(r['all_required_steps'] for r in rows),
                zero_ordered_steps=sum(r['ordered_ascent'] == r['ordered_descent'] == 0 for r in rows),
                skipped_first=sum(r['skips_first'] for r in rows),
                deadline_without_reach=sum(r['outcome']=='deadline' and not r['first_stair_observed'] for r in rows),
                deadline_without_first_support=sum(r['outcome']=='deadline' and not r['stable_first_support'] for r in rows),
                median_peak_advance_m=center(r['max_advance_m'] for r in rows),
                median_longest_requested_forward_hold_s=center(r['longest_requested_hold_s'] for r in rows),
                median_base_evaluation_return=center(r['reward'] for r in rows),
                sum_base_evaluation_return=float(sum(r['reward'] for r in rows)),
                outcomes=dict(Counter(r['outcome'] for r in rows)),
                landing=dict(total_reloads=len(events), episodes_with_reload=sum(bool(r['touchdowns']) for r in rows),
                             first_tread_reloads=len(first),
                             median_all_preload_m_s=center(e['preimpact_m_s'] for e in events),
                             median_first_tread_preload_m_s=center(e['preimpact_m_s'] for e in first),
                             median_first_tread_loaded_m_s=center(e['material_contact_m_s'] for e in first)))


def compare(study):
    matched, budget = verify_update(study)
    rows, seals = {}, {}
    seed, parent = matched['seed'], matched['parent_update']
    rows['parent'], seals['parent'] = score_panel(study.parent / f'frozen-{MATERIAL}',
                                                 matched['parent_sha256'], parent, seed)
    for arm in ('control', 'treatment'):
        rows[arm], seals[arm] = score_panel(study / f'frozen-{arm}', matched[arm]['sha256'], parent+1, seed)
    agreement = {}
    for arm in ('control', 'treatment'):
        paired = list(zip(rows['parent'], rows[arm], strict=True))
        id_keys = ('slot','course','rise_m','going_m','config_sha256','initial_physics_sha256','initial_body_sha256')
        require(all(all(a[k] == b[k] for k in id_keys) for a,b in paired),
                'Pairing requires identical geometry, rule, initial proprioception and physical state')
        agreement[arm] = sum(a['initial_depth_sha256'] == b['initial_depth_sha256'] for a,b in paired)
    stats = {arm: {kind:aggregate([r for r in group if kind=='all' or r['course']==kind])
                   for kind in ('all', 'up', 'down', 'continuous')} for arm,group in rows.items()}
    target = {}
    for arm, group in rows.items():
        trial, = [r for r in group if (r['course'],r['rise_m'],r['going_m']) == ('up',.05,.26)]
        target[arm] = trial
    pairs = list(zip(rows['control'], rows['treatment'], strict=True))
    common = [(a,b) for a,b in pairs if a['first_stair_observed'] and b['first_stair_observed']]
    common_reloads = [(a['first_tread_reload'], b['first_tread_reload']) for a,b in pairs
                      if a['first_tread_reload'] and b['first_tread_reload']]
    changes = Counter((a['outcome'],b['outcome']) for a,b in pairs)
    paired = dict(both_reached=len(common),
                  only_control_reached=sum(a['first_stair_observed'] and not b['first_stair_observed'] for a,b in pairs),
                  only_treatment_reached=sum(b['first_stair_observed'] and not a['first_stair_observed'] for a,b in pairs),
                  avoided_first_hit_both_reached=sum(a['first_collision'] and not b['first_collision'] for a,b in common),
                  new_first_hit_both_reached=sum(b['first_collision'] and not a['first_collision'] for a,b in common),
                  gained_safe=sum(not a['safe_complete'] and b['safe_complete'] for a,b in pairs),
                  lost_safe=sum(a['safe_complete'] and not b['safe_complete'] for a,b in pairs),
                  outcome_changes=[dict(control=a,treatment=b,count=n) for (a,b),n in sorted(changes.items())],
                  common_first_tread_reloads=len(common_reloads),
                  median_paired_first_tread_preload_delta_m_s=center(b['preimpact_m_s']-a['preimpact_m_s']
                                                                  for a,b in common_reloads),
                  median_paired_first_tread_load_delta_m_s=center(b['material_contact_m_s']-a['material_contact_m_s']
                                                               for a,b in common_reloads),
                  gained_stable_first=sum(not a['stable_first_support'] and b['stable_first_support'] for a,b in pairs),
                  lost_stable_first=sum(a['stable_first_support'] and not b['stable_first_support'] for a,b in pairs),
                  control_treatment_same_reset_depth=sum(a['initial_depth_sha256']==b['initial_depth_sha256'] for a,b in pairs))
    report = dict(scope='Single optimizer update, frozen mean actions, one repeated 75-condition grid per arm',
        estimator=MATERIAL, training=dict(protocol=SPEC, seed=seed, pooled_episodes=matched['episodes'],
            optimizer_steps_per_arm=budget[1], transitions_per_arm=budget[2], batch_sha256=matched['batch_sha256'],
            physical_receipt_sha256=matched['physical_receipt_sha256'], penalized_actions=matched['penalized_actions'],
            parameter_changes_from_parent=matched['parameter_changes_from_parent'],
            reward_delta=matched['reward_delta'], rewards={k:matched[k]['reward_sum'] for k in ('control','treatment')}),
        conditions_per_arm=75, reset_depth_matches_parent=agreement, seals=seals, counts=stats,
        paired=paired, target_up_5cm_26cm=target, rows=rows)
    replace_json(study / 'frozen-landing-comparison.json', report)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study', type=Path, help='Isolated touchdown-ppo directory')
    compare(cli.parse_args().study)
