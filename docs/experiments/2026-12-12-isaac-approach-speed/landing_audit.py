# Author: Codex (IIC)
"""Offline accepted-tick checks of readiness before liftoff, front-edge height and first support."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from simulation.isaaclab.stair_approach_speed_score import DT, FOOT_NAMES, SPEEDS, select, stream
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_first_contact import first_stair_contact_records
from simulation.isaaclab.stair_first_step_credit import toe_positions
from simulation.isaaclab.stair_safe_step_archive import first_support_timing


def describe(values):
    return dict(n=len(values), min=min(values,default=None), median=median(values) if values else None,
                max=max(values,default=None))


def check_liftoff(ticks, loads, side, threshold, first):
    """Final sustained unloading before the first encounter, using only platform/ground measurements."""
    total = loads.sum(axis=2)
    permitted = (ticks >= 500) & (ticks < first)
    loaded = total[:,side,1] >= threshold
    samples = np.flatnonzero(permitted & loaded)
    witness = dict(liftoff_tick=None, opposite_supported_pre_liftoff=None, min_opposite_bw_pre_liftoff=None)
    if not len(samples):
        return witness
    onset = int(ticks[samples[-1]] + 1)
    # Require at least 20 ms observed unload and 40 ms chronology before onset.
    # Crossing this load threshold is a proxy for takeoff, not clearance of the toe.
    if first - onset < 10 or onset < 520:
        return witness
    preceding = (ticks >= onset-20) & (ticks < onset)
    other = total[preceding,1-side]
    if len(other) != 20:
        raise ValueError('Missing physical measurements before liftoff')
    stable = (other[:,1] >= threshold) & (other[:,2] <= .20*other[:,1])
    witness.update(liftoff_tick=onset, opposite_supported_pre_liftoff=bool(np.all(stable)),
                   min_opposite_bw_pre_liftoff=float(np.min(other[:,1])/(threshold*10.)))
    return witness


def audit(source, rows, toes):
    path = Path(source['receipt'])
    doc = json.loads(path.read_text())
    raw_path = path.parent / doc['dataset']['path']
    if file_sha256(path)!=source['receipt_sha256'] or file_sha256(raw_path)!=source['dataset_sha256']:
        raise ValueError('Wrong raw receipt or archive')
    with np.load(raw_path,allow_pickle=False) as z:
        p = stream(z,'physics','slot accepted_tick foot_pose foot_surface_load')
        c = stream(z,'contact','slot accepted_tick sensor_id surface_id points')
    results = []
    for lane, row in zip(doc['lanes'], rows, strict=True):
        slot = lane['slot']
        if slot != int(row['slot']):
            raise ValueError('Order mismatch')
        pc, cc = select(p,slot),select(c,slot)
        ticks, loads = pc['accepted_tick'], pc['foot_surface_load']
        names, links = doc['surface_names'],doc['terrain_sensor_links']
        encounters = first_stair_contact_records(lane, names, links, cc['accepted_tick'], cc['sensor_id'],
                                                 cc['surface_id'], cc['points'])
        if not encounters:
            continue
        first = encounters[0]['tick']
        if first != int(row['first_stair_tick']):
            raise ValueError('Independent first encounter tick disagrees')
        first_sides = {ev['link'] for ev in encounters} & set(FOOT_NAMES)
        witness = lane['support'].get('forbidden_contact')
        strike = row['first_collision'] == 'True'
        foot = witness['link'] if strike else next(iter(first_sides)) if len(first_sides)==1 else None
        upward = bool(strike and lane['course']!='down' and witness['surface']=='iic_tread_1'
                      and witness['link'] in FOOT_NAMES)
        info=dict(slot=slot, course=lane['course'], rise_m=lane['rise_m'], going_m=lane['going_m'], first=first,
                  clean=not strike, first_link=foot, upward_first_impact=upward, toe_z_minus_first_riser_m=None,
                  toe_x_minus_first_riser_m=None, stable_from_clean_ms=None, stable_same_initial_foot=None,
                  liftoff_tick=None, opposite_supported_pre_liftoff=None, min_opposite_bw_pre_liftoff=None)
        if foot in FOOT_NAMES:
            side=FOOT_NAMES.index(foot)
            info.update(check_liftoff(ticks, loads, side, lane['support']['support_threshold_n'], first))
            if upward:
                last, = np.flatnonzero(ticks==first-1)
                toe = toe_positions(pc['foot_pose'][last:last+1], toes)[0,side]
                info['toe_z_minus_first_riser_m']=float(toe[2]-lane['rise_m'])
                info['toe_x_minus_first_riser_m']=float(toe[0]-lane['course_geometry']['geometry']['start_x_m'])
        support = first_support_timing(lane,ticks,loads[:,:,names.index('iic_tread_1')],DT)
        if info['clean'] and row['stable_first_support']=='True':
            if support['tick'] < first:
                raise ValueError('Stabilization predates first contact')
            info['stable_from_clean_ms'] = (support['tick']-first)*2
            same = {s.split('_')[0] for s in first_sides} & set(support['feet'])
            info['stable_same_initial_foot']=bool(same)
        results.append(info)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel',type=Path,help='Directory containing scored conditions.csv and speed-comparison.json')
    args=parser.parse_args()
    doc=json.loads((args.panel/'speed-comparison.json').read_text())
    with (args.panel/'conditions.csv').open() as f:
        rows=list(csv.DictReader(f))
    out={}
    all_events=[]
    for speed in SPEEDS:
        label=f'{speed:.2f}'
        source=doc['arms'][label]['source']
        selected=[r for r in rows if float(r['speed_m_s'])==speed]
        data=audit(source,selected,np.array(doc['toe_landmarks_foot_local_m']))
        for event in data:
            all_events.append(dict(speed_m_s=speed,**event))
        hit=[d for d in data if d['upward_first_impact']]
        landing=[d for d in data if d['clean'] and d['stable_from_clean_ms'] is not None]
        pre_slip=[r for r in selected if r['slip_before_contact']=='True']
        def toe_summary(hits):
            return dict(strikes=len(hits), below_top=sum(d['toe_z_minus_first_riser_m']<0 for d in hits),
                        toe_z_relative_top_m=describe([d['toe_z_minus_first_riser_m'] for d in hits]),
                        toe_x_relative_edge_m=describe([d['toe_x_minus_first_riser_m'] for d in hits]))
        phases={}
        for name, ev in [('all',data),('clean',[e for e in data if e['clean']]),('collision',[e for e in data if not e['clean']])]:
            obs=[d for d in ev if d['liftoff_tick'] is not None]
            phases[name]=dict(encounters=len(ev), observable_last_load_loss=len(obs),
                              opposite_stable_40ms_before_loss=sum(d['opposite_supported_pre_liftoff'] for d in obs))
        out[label]=dict(receipt_sha256=source['receipt_sha256'], attempts=len(selected),
            precontact_slip=dict(n=len(pre_slip),feet=dict(Counter(r['slip_foot'] for r in pre_slip)),
                trigger=dict(Counter(r['slip_trigger'] for r in pre_slip)),
                time_s=describe([int(r['slip_tick'])*DT for r in pre_slip]),
                top_load_n=describe([float(r['slip_top_load_n']) for r in pre_slip]),
                contiguous_distance_mm=describe([1000*float(r['slip_contiguous_path_m']) for r in pre_slip])),
            opposite_stance_prior_to_liftoff=phases,
            first_upward_riser_impacts=toe_summary(hit), first_upward_20cm_impacts=toe_summary([d for d in hit if d['rise_m']==.20]),
            clean_first_contacts=sum(d['clean'] for d in data), first_supports_after_clean=len(landing),
            qualified_initial_contact_foot=sum(d['stable_same_initial_foot'] for d in landing),
            first_contact_to_qualified_support_ms=describe([d['stable_from_clean_ms'] for d in landing]),
            same_initial_contact_foot_delay_ms=describe([d['stable_from_clean_ms'] for d in landing if d['stable_same_initial_foot']]))
    csv_path=args.panel/'first-step-phases.csv'
    with csv_path.open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=all_events[0],lineterminator='\n')
        writer.writeheader(); writer.writerows(all_events)
    result=dict(source_conditions_sha256=file_sha256(args.panel/'conditions.csv'),phase_csv_sha256=file_sha256(csv_path),
                method='All observed encounters. A single identifiable first-contact foot or the collision witness defines '
                       'the foot. Last swing onset is the tick after its final >=10% BW observation, with >=20 ms '
                       'subsequent unloading prior to encounter. Contralateral support requires >=10% BW and <=0.20 m/s '
                       'force-weighted tangential slip continuously for the preceding 40 ms. Toe clearance here is height '
                       'on the immediately preceding accepted 2 ms sample relative to the top of the first ascending '
                       'riser. This includes continuous courses. Delay is from initial positive contact to the 20th '
                       'qualified tick of any same-foot consecutive load window. Same-initial-foot delay requires intersection '
                       'of the incident feet and the first feet reaching support. Measures are conditional on observed '
                       'exposure, and landing delay is conditional on stable support.', arms=out)
    (args.panel/'first-step-phases.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
