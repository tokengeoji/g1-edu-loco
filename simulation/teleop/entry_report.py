# Author: Codex (IIC)
"""Audit matching and aggregate the half-metre handoff experiments. No trace exports."""
from collections import Counter
from statistics import median
import json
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


if __name__ == '__main__':
    data = []
    for filename in sys.argv[1:]:
        with open(filename) as f:
            data.extend(map(json.loads, f))
    print(json.dumps(report(data),ensure_ascii=False,indent=2))
