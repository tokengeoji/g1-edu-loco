"""Separate support and completion from simulated safety on an already audited panel."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median
import sys
import math


def angle_counts(rows):
    def peak(r, kind):
        return math.degrees(max((v[1] for v in r['axis'][kind].values()), default=0.))
    urdf = [peak(r, 'urdf') for r in rows]
    control = [peak(r, 'edu') for r in rows]
    only = [r for r in rows if r['axis']['edu'] and not r['axis']['urdf']]
    return dict(n=len(rows), urdf=sum(x>0 for x in urdf), edu=sum(x>0 for x in control),
                edu_only=len(only), edu_only_by_joint=dict(Counter(j for r in only for j in r['axis']['edu'])),
                urdf_gt_one_degree=sum(x>1. for x in urdf),
                urdf_median_if_exceeded_deg=median(x for x in urdf if x>0) if any(urdf) else None,
                urdf_peak_deg=max(urdf, default=None))


def stats(rows):
    done = [r for r in rows if r['outcome'] == 'complete']
    groups = dict(completions=done,
                  same_foot=[r for r in done if r['level'] == 10],
                  plus_landing=[r for r in done if r['level'] == 10 and r['flat']],
                  plus_vertical=[r for r in done if r['level'] == 10 and r['flat'] and r['vertical_support']],
                  alternating=[r for r in done if r['level'] == 10 and r['flat'] and r['vertical_support']
                               and r['seq'] in ('LRLRLRLRLR','RLRLRLRLRL')])
    out = {'angle_all': angle_counts(rows), 'angle_completed': angle_counts(done)}
    for key, group in groups.items():
        limits = ('urdf', 'edu', 'velocity', 'torque')
        def violations(r):
            return any(r['axis'][k] for k in limits)
        peaks = [max(c['peak_n'] for c in r['contacts'].values()) for r in group if r['contacts']]
        links = Counter(name for r in group for name in r['contacts'])
        out[key] = dict(n=len(group), safe=sum(r['safe'] for r in group),
                        nonfoot=len(peaks),links=dict(links),
                        nonfoot_peak_normal_N_median=median(peaks) if peaks else None,
                        actual_limits=sum(violations(r) for r in group),
                        actual_by_category={k:sum(bool(r['axis'][k]) for r in group) for k in limits},
                        both=sum(violations(r) and bool(r['contacts']) for r in group),
                        preclip_target_outside=sum(bool(r['axis']['raw_target']) for r in group))
    return out


def panel(path):
    proof = json.loads((path/'verified.json').read_text())
    assert proof['verified'] and proof['episodes'] == 200
    rows = list(map(json.loads, (path/'details.jsonl').read_text().splitlines()))
    assert len(rows)==200
    summary = json.loads((path/'summary.json').read_text())
    agg = {}
    for di in ('UP','DOWN'):
        part = [r for r in rows if r['di']==di]
        assert len(part)==100 and {r['index'] for r in part}==set(range(1,101))
        if not all(type(r['vertical_support']) is bool for r in part):
            raise ValueError('vertical support not recorded')
        result = stats(part)
        assert summary[di]['counts']==[len(part),result['completions']['n'],result['completions']['safe']]
        agg[di] = result
    return dict(details_sha256=hashlib.sha256((path/'details.jsonl').read_bytes()).hexdigest(),
                ticks=proof['physics_ticks'], groups=agg)


if __name__=='__main__':
    results={Path(p).name:panel(Path(p)) for p in sys.argv[1:]}
    assert results and len(results)==len(sys.argv)-1
    print(json.dumps(results,indent=2,allow_nan=False))
