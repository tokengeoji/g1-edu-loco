"""Independently verify all loaded-sole contact points of a frozen native material panel."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from simulation.isaaclab.stair_contact_motion import LEGACY, MATERIAL
from simulation.isaaclab.stair_first_contact import analyze
from simulation.isaaclab.stair_slip import MATERIAL_GAIT_RULE_ID, SAFE_GAIT_RULE_ID
from simulation.isaaclab.stair_slip_finish_points import verify_panel
from simulation.isaaclab.stair_slip_history_inputs import digest


def verify(receipt):
    archive = json.loads(receipt.read_text())
    seal = dict(receipt=str(receipt.resolve()), receipt_sha256=digest(receipt), dataset_sha256=archive['dataset']['sha256'])
    if receipt.parent.name != seal['receipt_sha256'] or archive['policy_mode'] != 'student_mean':
        raise ValueError('Expected a content-addressed deterministic evaluation receipt')
    if archive['gait_rule_id'] != MATERIAL_GAIT_RULE_ID or SAFE_GAIT_RULE_ID != MATERIAL_GAIT_RULE_ID:
        raise ValueError('Material scoring must be active in both the verifier and the recorded panel')
    if len(archive['lanes']) != 75 or len({(r['course'],r['rise_m'],r['going_m']) for r in archive['lanes']}) != 75:
        raise ValueError('Incomplete condition matrix')
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'seal.json'
        path.write_text(json.dumps(seal))
        finishes, prefixes = verify_panel(path, MATERIAL)
    first = analyze(receipt)
    cells = []
    for i, (r, contact, motions) in enumerate(zip(archive['lanes'],first,prefixes['lanes'],strict=True)):
        if [r['slot'],contact['slot'],motions['slot']] != [i]*3:
            raise ValueError('Unmatched contact, slip and control stream slot')
        support = r['support']
        ascent, descent = support['ascent_levels'], support['descent_levels']
        cells.append(dict(slot=i,course=r['course'],rise_m=r['rise_m'],going_m=r['going_m'],
                          outcome=r['outcome'],first_contact=contact['first_stair_contact_observed'],
                          first_collision=contact['collision_on_first_stair_contact'],
                          first_stable=(not contact['first_stair_contact_later_treads_only']
                                        and bool(descent if r['course']=='down' else ascent)),
                          ascent_levels=ascent,descent_levels=descent,bilateral_stop_s=support['bilateral_stop_contact_s'],
                          passing=r['outcome']=='complete', return_sum=r['reward'],slip_witness=motions['first_witness'][MATERIAL]))
    def summarize(subset):
        return dict(attempts=len(subset),reached=sum(c['first_contact'] for c in subset),first_collision=sum(c['first_collision'] for c in subset),
                    first_stable=sum(c['first_stable'] for c in subset),four_ascent=sum(c['ascent_levels']==4 for c in subset),
                    four_descent=sum(c['descent_levels']==4 for c in subset),safe_completions=sum(c['passing'] for c in subset),
                    terminal_causes=dict(Counter(c['outcome'] for c in subset)),mean_return=sum(c['return_sum'] for c in subset)/len(subset))
    counts = Counter((row['first_witness'][LEGACY] is not None, row['first_witness'][MATERIAL] is not None)
                     for row in prefixes['lanes'])
    agreement = dict(legacy_and_material=counts[True,True],legacy_only=counts[True,False],
                     material_only=counts[False,True],neither=counts[False,False])
    result = dict(raw_slip_guard_agreement_over_actual_prefix=agreement,run_id=archive['run_id'],seed=archive['seed'],gait_rule_id=archive['gait_rule_id'],
                  checkpoint_sha256=archive['checkpoint_sha256'],behavior_policy_sha256=archive['behavior_policy_sha256'],
                  **seal,raw=prefixes['raw'],raw_physics_force_and_contact_point_checks='75/75',
                  independent_safe_finishes=finishes,first_contact_and_trajectories=summarize(cells),
                  course_results={course:summarize([c for c in cells if c['course']==course]) for course in ('up','down','continuous')},
                  up_5cm_26cm=summarize([c for c in cells if (c['course'],c['rise_m'],c['going_m'])==('up',.05,.26)]),
                  native_slip_fails=prefixes['native_slip_failures'],legacy_and_native_by_native_slip_end=prefixes['other_estimator_violated_by_native_slip_endpoint'],cells=cells)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('receipt',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args()
    verified=verify(args.receipt)
    with args.output.open('x') as dest:
        json.dump(verified,dest,indent=2,allow_nan=False);dest.write('\n')
