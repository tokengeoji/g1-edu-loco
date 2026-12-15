# Author: Codex (IIC)
"""Compare same-seed, frozen pre/post heading study, including the common-contact subset."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_entry_evaluation_score import grade
from simulation.isaaclab.stair_train import replace_json


def summarize(cells):
    reached = [row for row in cells if row['first_stair_observed']]
    headings = np.array([r['precontact_yaw_deg'] for r in reached])
    offsets = 100*np.array([r['precontact_lateral_m'] for r in reached])
    return dict(attempts=len(cells), reached=len(reached), first_collisions=sum(x['first_collision'] for x in cells),
                stable_first=sum(x['stable_first_support'] for x in cells), safe=sum(x['safe_complete'] for x in cells),
                precontact_yaw_deg_median=float(np.median(headings)) if len(headings) else None,
                precontact_abs_yaw_deg_median=float(np.median(abs(headings))) if len(headings) else None,
                precontact_y_cm_median=float(np.median(offsets)) if len(offsets) else None,
                precontact_abs_y_cm_median=float(np.median(abs(offsets))) if len(offsets) else None,
                mean_original_return=float(np.mean([r['reward'] for r in cells])),
                terminals=dict(Counter(x['outcome'] for x in cells)))


def compare(study):
    rows, seals = {}, {}
    for arm in ('control','treatment'):
        cells, src = grade(study/('frozen-'+arm))
        rows[arm] = cells
        seals[arm] = {k:src[k] for k in ('update','seed','rollout','checkpoint_sha256','actor_sha256','receipt','receipt_sha256','dataset_sha256')}
        native_receipt = Path(src['receipt'])
        native = json.loads(native_receipt.read_text())
        archive = native_receipt.parent/native['dataset']['path']
        seals[arm].update(raw_path=str(archive),raw_bytes=archive.stat().st_size,checkpoint_path=native['checkpoint_path'])
    base = [(a,b) for a,b in zip(rows['control'],rows['treatment'],strict=True)]
    for a,b in base:
        assert (a['slot'],a['course'],a['rise_m'],a['going_m'])==(b['slot'],b['course'],b['rise_m'],b['going_m'])
    assert seals['control']['update']==seals['treatment']['update'] and seals['control']['seed']==seals['treatment']['seed']==31001
    common = [(a,b) for a,b in base if a['first_stair_observed'] and b['first_stair_observed']]
    result = dict(seals=seals, scored='frozen 75-course panels, independent Isaac processes', initial_match={
            key: sum(a[key]==b[key] for a,b in base)
            for key in ('initial_physics_sha256','initial_body_sha256','initial_depth_sha256','config_sha256')},
        all_episodes={arm:{course:summarize([r for r in cells if course=='overall' or r['course']==course])
                           for course in ('overall','up','down','continuous')} for arm,cells in rows.items()},
        paired_first_contact=dict(both_reached=len(common),only_control=sum(a['first_stair_observed'] and not b['first_stair_observed'] for a,b in base),
                                 only_treatment=sum(b['first_stair_observed'] and not a['first_stair_observed'] for a,b in base),
                                 control=summarize([a for a,b in common]),treatment=summarize([b for a,b in common]),
                                 avoided_hits=sum(a['first_collision'] and not b['first_collision'] for a,b in common),
                                 new_hits=sum(b['first_collision'] and not a['first_collision'] for a,b in common)))
    if result['initial_match']['initial_physics_sha256']!=75 or result['initial_match']['config_sha256']!=75:
        raise ValueError('Paired panels did not use identical physical reset states and geometry')
    # Use the same 500 Hz filtered-axis definitions and reference gait
    # deadbands as the trainer and keep each exposure denominator visible.
    yaw_and_sway = {}
    heading_rows = {}
    for arm,filename in (('parent','265-parent-heading.json'),('control','control-heading.json'),('treatment','treatment-heading.json')):
        scored = json.loads((study/filename).read_text())
        if arm != 'parent' and scored['dataset_sha256'] != seals[arm]['dataset_sha256']:
            raise ValueError('Heading/sway scorer and course panel use different data')
        heading_rows[arm] = {row['slot']:row for row in scored['per_slot']}
        by_group = {'overall':scored['overall'],**scored['by_course']}
        evidence = {}
        for course,group in by_group.items():
            exposed = group['straight_ticks']
            keys = ('episodes','reached','first_hits','safe','yaw_left_at_contact','position_left_at_contact',
                    'precontact_200ms_signed_yaw_deg','precontact_200ms_abs_signed_yaw_deg','precontact_200ms_y_cm',
                    'cycle_abs_signed_yaw_deg','cycle_lateral_drift_cm','cycle_both_direction_excursion_cm',
                    'peak_two_sided_sway_cm','mean_two_sided_sway_cm','peak_filtered_abs_offset_cm',
                    'mean_filtered_abs_yaw_deg','mean_filtered_abs_offset_cm','peak_abs_roll_deg',
                    'straight_ticks','yaw_penalized_ticks','drift_penalized_ticks','sway_penalized_ticks','sway_penalized_lanes')
            values = {name:group[name] for name in keys}
            for name in ('yaw','drift','sway'):
                values[name+'_penalized_fraction_of_straight_ticks'] = group[name+'_penalized_ticks']/exposed if exposed else None
            evidence[course] = values
        yaw_and_sway[arm] = dict(source=filename,dataset_sha256=scored['dataset_sha256'],by_course=evidence)
    result['heading_drift_and_bilateral_sway'] = yaw_and_sway
    delta = {}
    for key in ('mean_abs_yaw_deg','mean_abs_offset_cm','peak_sway_cm','mean_sway_cm','peak_abs_roll_deg'):
        paired_values = [(heading_rows['control'][slot]['straight'][key],heading_rows['treatment'][slot]['straight'][key])
                         for slot in sorted(heading_rows['control'])]
        differences = np.asarray([t-c for c,t in paired_values if c is not None and t is not None])
        delta[key] = dict(paired_slots=len(differences),median_treatment_minus_control=float(np.median(differences)) if len(differences) else None,
                          lower_in_treatment=int((differences<0).sum()),equal=int((differences==0).sum()),higher_in_treatment=int((differences>0).sum()))
    result['per_episode_straight_exposure_paired_differences'] = delta
    same_episodes = {}
    for phase,keys in (('last_200ms',('yaw_deg','abs_signed_yaw_deg','y_cm')),
                       ('cycle',('yaw_deg','abs_signed_yaw_deg','drift_cm','yaw_residual_p95_deg','both_direction_excursion_cm','peak_abs_roll_deg'))):
        same_episodes[phase] = {}
        agreed = [(heading_rows['control'][i][phase],heading_rows['treatment'][i][phase])
                  for i in sorted(heading_rows['control'])
                  if heading_rows['control'][i][phase] is not None and heading_rows['treatment'][i][phase] is not None]
        for key in keys:
            values = np.array([(x[key],y[key]) for x,y in agreed if x.get(key) is not None and y.get(key) is not None])
            if not len(values):
                same_episodes[phase][key] = {'paired_slots':0}
                continue
            diffs = values[:,1] - values[:,0]
            same_episodes[phase][key] = dict(paired_slots=len(values),control_median=float(np.median(values[:,0])),
                    treatment_median=float(np.median(values[:,1])),paired_delta_median=float(np.median(diffs)),
                    control_median_abs=float(np.median(np.abs(values[:,0]))),treatment_median_abs=float(np.median(np.abs(values[:,1]))))
    result['both_arms_reached_valid_contact_or_support_cycle'] = same_episodes
    replace_json(study/'frozen-comparison.json', result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path)
    compare(parser.parse_args().study)
