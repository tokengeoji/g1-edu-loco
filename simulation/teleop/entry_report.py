# Author: Codex (IIC)
"""Audit matching and aggregate the half-metre handoff experiments. No trace exports."""
from collections import Counter
from statistics import median
import json
import math
import sys


def stats(rows, field):
    values = [r[field] for r in rows if field in r]
    return [round(f(values), 5) for f in (min, median, max)] if values else None


def report(rows, count=100):
    by_key = {(r['variant'],r['direction'],r['index']):r for r in rows}
    variants = ('moving','stop','pause','standing','slew')
    if len(rows) != len(by_key) or len(rows) != count*2*len(variants):
        raise ValueError('unexpected count or repeated cases')
    output = {}
    for direction in ('UP','DOWN'):
        subset = {v:[by_key[v,direction,i] for i in range(1,count+1)] for v in variants}
        for direct, stopped, pause, base, slew in zip(*subset.values()):
            for r in (direct, stopped, pause, slew):
                for name in ('initial_m','event_m','event_vx','double_support'):
                    if r.get(name) != direct.get(name):
                        raise ValueError('unmatched approach '+name)
                if 'event_m' in r and not 0. < r['event_m'] <= .5:
                    raise ValueError('event outside approach')
                if 'switch_m' in r and not r.get('continuous'):
                    raise ValueError('pose discontinuity')
                if r['safe'] and ('switch_m' not in r or not r['ordinary'] or r['level']!=10):
                    raise ValueError('invalid safe arrival')
            if 'switch_m' in direct:
                if slew['original_jump_rad'] != direct['jump_rad'] or slew['jump_ratio'] > 1+1e-8:
                    raise ValueError('handoff reference or limiter')
                if any(r['switch_m'] != direct['event_m'] for r in (direct,pause,slew)):
                    raise ValueError('trigger did not match')
            if base['initial_m'] != .5:
                raise ValueError('standing distance')
        metrics = {}
        for variant, trials in subset.items():
            switched = [x for x in trials if 'switch_m' in x]
            m = dict(n=count, events=sum('event_m' in x for x in trials), switches=len(switched),
                     ordinary=sum(x['ordinary'] for x in trials),safe=sum(x['safe'] for x in trials),
                     reasons=Counter(x['reason'] for x in trials),
                     progress_ge_1_to_10=[sum(x['level']>=i for x in trials) for i in range(1,11)])
            for name in ('initial_m','event_m','event_vx','switch_m','switch_vx','go_m','jump_rad','jump_ratio'):
                m[name+'_min_median_max'] = stats(trials,name)
            if variant=='stop':
                m['unsettled_end_m_min_median_max'] = stats([x for x in trials if 'switch_m' not in x],'end_m')
            if switched:
                m['jump_over_one_cycle'] = sum(x['jump_ratio']>1+1e-8 for x in switched)
                m['jump_joint'] = Counter(x['jump_joint'] for x in switched)
                failures = [x for x in switched if not x['safe']]
                m['failures_by_online_level'] = Counter(x['level'] for x in failures)
                m['first_second_failures'] = sum(x['time_s']-x['switch_tick']*.02 < 1. for x in failures)
                m['right_ankle_pitch_by_online_level'] = Counter(
                    x['level'] for x in failures if 'right_ankle_pitch_joint' in x['reason'])
                m['contacts_by_online_level'] = Counter(
                    x['level'] for x in failures if '발 이외의 접촉' in x['reason'])
                for status in (True, False):
                    group = [x for x in switched if x['double_support']==status]
                    m['double_support_at_event_'+str(status)] = [sum(x['safe'] for x in group),len(group)]
            if variant in ('slew','pause'):
                m['paired_vs_moving'] = Counter(('both' if b['safe'] else 'lost') if a['safe']
                                                else ('gained' if b['safe'] else 'neither')
                                                for a,b in zip(subset['moving'],trials))
            metrics[variant] = m
        output[direction] = metrics
    return output


def stopped_report(rows, count=100):
    """Count every start, including blocked handoffs, and check generated pairs."""
    groups, starts, distinct, approaches = {}, {}, {}, {}
    fingerprints = {r.get('evaluation_sha256') for r in rows}
    if len(fingerprints) > 1 or any(f is not None and (not isinstance(f,str) or len(f)!=64
            or set(f)-set("0123456789abcdef")) for f in fingerprints):
        raise ValueError('different policies, controls or judges')
    for r in rows:
        if (r['variant'] not in ('settled','balanced','public','u346','public_limit','u346_limit',
                                'hip_only','ankle_only') or r['direction'] not in ('UP','DOWN')
                or not 1 <= r['index'] <= count or r['speed'] not in (.45,.50,.55)
                or type(r['safe']) is not bool or type(r['ordinary']) is not bool
                or r['safe'] != (r['reason']=='safe')):
            raise ValueError('unexpected stopped trial')
        if r.get('stamped') and not r['delay']:
            raise ValueError('delivery feedback without latency')
        prior = r.get('prior_goal', 'target')
        if prior == 'measured_pose_proxy':
            prior = 'pose'
        if prior not in ('target','pose','load','load10') or (prior != 'target' and
                (r['variant'] != 'settled' or r.get('probe') != 'depth60' or r['speed'] != .50)):
            raise ValueError('unexpected history diagnostic')
        if r.get('load_scale') != ((1.1 if r['index']%2 else .9) if prior == 'load10' else None):
            raise ValueError('incorrect torque perturbation')
        spec = tuple(r[k] for k in ('variant','panel','speed','jitter','delay')) + (
            r.get('stamped',False),prior,r.get('probe','none'))
        if r['variant'] in ('public_limit','u346_limit'):
            if (r['limited_cycles'] < 0 or not 0. <= r['max_projection_rad'] < math.inf
                    or bool(r['limited_cycles']) != bool(r['max_projection_rad'])):
                raise ValueError('invalid projection')
        key = r['direction'], r['index']
        group = groups.setdefault(spec,{})
        if key in group:
            raise ValueError('duplicate trial')
        group[key] = r
        start = r['initial_m'],r['y'],r['seed']
        pair = (r['panel'],r['index'],r['direction'] if not r['panel'] else None)
        if start != starts.setdefault(pair,start):
            raise ValueError('unmatched initial states')
        if r['panel'] and pair != distinct.setdefault(start[:2],pair):
            raise ValueError('reused start')
        if not (.72-1e-10 <= start[0] <= .86+1e-10 and abs(start[1]) <= .10):
            raise ValueError('outside approach')
        # Stage two (speed, delay, extra feedback) must not change the approach.
        trial = (r['panel'],key,r['jitter'],spec[-1])
        before = tuple(r.get(k) for k in ('mark','dwell','event_tick','event_m','hold_tick',
                                          'switch_tick','switch_m','speed_norm','min_load','foot_gap_m'))
        if before != approaches.setdefault(trial,before):
            raise ValueError('mismatched approach')
        if 'switch_m' in r:
            if not (r['continuous'] and r['stable_ticks'] >= r['dwell'] >= 180
                    and .45 <= r['switch_m'] <= .55 and r['min_load'] >= .35
                    and r['speed_norm'] <= .03 and r['omega_norm'] <= .08
                    and r['event_tick'] <= r['hold_tick'] < r['switch_tick']):
                raise ValueError('unsafe transfer')
        if r['safe'] and not (r['ordinary'] and 'switch_m' in r and r['reason']=='safe'
                              and r['verified_rest_ticks']==r['dwell'] and r['rest_load_min']>=.35
                              and r['rest_speed_max']<=.03 and r['rest_spin_max']<=.08
                              and r['rest_joint_speed_max']<=.30 and r['level']==r['strict_level']==10
                              and len(r['sequence'])==10 and not set(r['sequence'])-set('LR')
                              and r['flat_ok'] and math.isfinite(r['advance']) and r['advance']>=1.):
            raise ValueError('unverified safe result')
        if r.get('evaluation_sha256') and (r['safe'] or 'torque_error_nm' in r) and not (
                0. <= r['torque_error_nm'] <= 1.e-8 and r['brake_ticks'] >= 0
                and 0. <= r['brake_max_nm'] <= 15.+1.e-8 and 'trip_tick' not in r
                and (r['variant'] in ('settled','ankle_only') or (r['brake_ticks']==0 and r['brake_max_nm']==0.))):
            raise ValueError('unverified ankle torque')
    if not groups:
        raise ValueError('no trials')
    reports = []
    for spec, group in sorted(groups.items()):
        if len(group)!=2*count:
            raise ValueError('missing episodes')
        result = dict(zip(('variant','panel','speed','jitter','delay','stamped','prior_goal','probe'),spec))
        if result['prior_goal'] == 'target':
            del result['prior_goal']
        if rows[0].get('evaluation_sha256'):
            result['evaluation_sha256'] = rows[0]['evaluation_sha256']
        for di in ('UP','DOWN'):
            trials = [group[di,i] for i in range(1,count+1)]
            successes = sum(r['safe'] for r in trials)
            # Lower endpoint of the two-sided Wilson 95% interval.
            p, z = successes/count, 1.96
            lower = (p+z*z/(2*count)-z*math.sqrt((p*(1-p)+z*z/(4*count))/count))/(1+z*z/count)
            m = dict(n=count, switches=sum('switch_m' in r for r in trials),
                     ordinary=sum(r['ordinary'] for r in trials), safe=successes,
                     lower95=round(lower,4), reasons=Counter(r['reason'] for r in trials),
                     online_progress=[sum(r['level']>=i for r in trials) for i in range(1,11)],
                     geometry_shortfall=Counter(r['strict_level'] for r in trials if r['ordinary'] and not r['safe']))
            for field in ('event_m','switch_m','speed_norm','min_load','rest_motion_m',
                          'foot_gap_m','jump_ratio','correction_cycles','jump_rad'):
                m[field+'_min_median_max'] = stats(trials,field)
            m['brake_to_start_s_min_median_max'] = stats(
                [dict(seconds=(r['switch_tick']-r['event_tick'])*.02) for r in trials if 'switch_m' in r],
                'seconds')
            # Both distances are measured from the pelvis to the same first riser.
            m['braking_m_min_median_max'] = stats(
                [dict(m=r['event_m']-r['switch_m']) for r in trials if 'switch_m' in r], 'm')
            m['mean_vx_after_switch_safe_mps_min_median_max'] = stats(
                [dict(v=(r['switch_m']-r['end_m'])/(r['time_s']-.02*r['switch_tick']))
                 for r in trials if r['safe']], 'v')
            m['advance_safe_m_min_median_max'] = stats([r for r in trials if r['safe']], 'advance')
            m['failed_by_online_level'] = Counter(r['level'] for r in trials if not r['safe'])
            m['failures_before_stairs'] = sum(r['phase']=='flat' for r in trials)
            if spec[0] in ('public_limit','u346_limit'):
                for field in ('limited_cycles','max_projection_rad'):
                    m[field+'_min_median_max'] = stats(trials,field)
            if 'evaluation_sha256' in result:
                verified = [r for r in trials if 'torque_error_nm' in r]
                m['motor_torque_checks'] = len(verified)
                m['safe_with_ankle_braking'] = sum(r['safe'] and r['brake_ticks']>0 for r in verified)
                m['safe_with_target_adjustment'] = sum(r['safe'] and r.get('correction_cycles',0)>0
                                                       for r in verified)
                m['first_support_safe'] = Counter(r['sequence'][0] for r in verified if r['safe'])
                for field in ('brake_ticks','brake_max_nm','torque_error_nm'):
                    m[field+'_max'] = max((r[field] for r in verified),default=None)
                m['trips'] = {}
                for r in trials:
                    if 'trip_joint' not in r:
                        continue
                    k = r['trip_joint']+' '+r['trip_limit']
                    trip = m['trips'].setdefault(k,dict(count=0,max_excess=0.,by_level=Counter()))
                    trip['count'] += 1
                    trip['max_excess'] = max(trip['max_excess'],r['excess'])
                    trip['by_level'][r['level']] += 1
                m['body_contacts'] = Counter(
                    r['trip_body']+' '+r['trip_geom'] for r in trials if 'trip_body' in r)
            base = groups.get(('balanced',)+spec[1:])
            if base and spec[0] in ('settled','hip_only','ankle_only'):
                m['paired_vs_balanced'] = Counter(
                    ('both' if r['safe'] else 'lost') if base[di,r['index']]['safe']
                    else ('gained' if r['safe'] else 'neither') for r in trials)
            if result['probe']=='depth60':
                ages = Counter()
                for r in trials:
                    bins = {int(k):v for k,v in r['image_age_ms'].items()}
                    if (r['depth_hz']!=60 or set(bins)-{20,25,30} or not bins
                            or any(type(n) is not int or n<=0 for n in bins.values())):
                        raise ValueError('unexpected camera timing')
                    ages.update(bins)
                m['image_age_ms'] = ages
            elif result['probe']!='none':
                field = 'pitch_deg' if result['probe']=='mount' else 'friction'
                m[field] = {v:dict(n=sum(r[field]==v for r in trials),
                                   safe=sum(r[field]==v and r['safe'] for r in trials))
                            for v in sorted({r[field] for r in trials})}
            result[di] = m
        reports.append(result)
    return reports


if __name__ == '__main__':
    data = []
    stopped = sys.argv[1:2] == ['--stopped']
    for filename in sys.argv[2 if stopped else 1:]:
        with open(filename) as f:
            data.extend(map(json.loads, f))
    print(json.dumps((stopped_report if stopped else report)(data),ensure_ascii=False,indent=2,allow_nan=False))
