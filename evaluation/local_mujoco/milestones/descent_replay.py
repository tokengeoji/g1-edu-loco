"""Replay a saved MuJoCo descent panel in the same local container. Keep only aggregates."""
from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np

from course_exit import classify, arrival_exit, arrival_summary
from guard_axes import triggering_axes
from verify_ticks import require
import raw_eval as ev


def one(saved):
    mode = saved['model']
    ev.mode = mode
    r = ev.trial((mode, 'DOWN', saved['index'], .50, .18, .29, 10, 1))
    require(r == saved, ('trace or trial mismatch', saved['id']))
    row = dict(outcome=r['outcome'], level=r['level'])
    path = Path('output')/mode/(r['id']+'.npz')
    with np.load(path, allow_pickle=False) as z:
        if r['outcome'] == 'exit':
            row['cause'] = classify(z, r)
            if r['arrive'] is not None:
                row['arrival'] = arrival_exit(z, r, row['cause'])
        if r['outcome'] == 'guard':
            h = json.loads(Path('after1/hardware.json').read_text())
            names = z['joint_names'].tolist()
            state, bounds = z['state'], z['bounds']
            axes = triggering_axes(state, bounds, names, h)
            require(len(axes) == 1 and axes[0].endswith(('+', '-')), 'expected one angle trip')
            axis, sign = axes[0][:-1], axes[0][-1]
            j = names.index(axis)
            lo, hi, edu_lo, edu_hi = bounds[:4, j]
            require(lo == edu_lo and hi == edu_hi, 'compare only identical position limits')
            raw = z['control'][:, -58+j]
            require(len(raw) == (len(state)+3)//4 and r['hz'] == 200, '200/50 Hz')
            goals = np.clip(raw, lo, hi)
            gap = hi-goals if sign == '+' else goals-lo
            q, v, torque = state[-1, [j, j+29, j+58]]
            # Last 100 ms, including the trip, with held targets expanded to physics ticks.
            recent = np.repeat(gap, 4)[:len(state)][-20:]
            foot = z['body_names'].tolist().index(axis.split('_')[0]+'_ankle_roll_link')
            c = z['contact_extra']
            ids = (c[:, 0] == r['steps']) & (c[:, 1] == foot) & (c[:, 3] > 0)
            surfaces = sorted({str(z['geom_names'][int(i)]) for i in c[ids, 2]})
            row.update(axis=axes[0], last_gap_deg=float(np.rad2deg(recent[-1])),
                       min_gap_deg=float(np.rad2deg(min(recent))),
                       excess_deg=float(np.rad2deg(max(q-hi,lo-q))),
                       speed_rad_s=float(v), applied_Nm=float(torque),
                       foot_surface=','.join(surfaces) or 'none')
    path.unlink()  # Only the reproduced and hash-verified duplicate.
    return row


def summarize(rows):
    if not rows:
        return dict(n=0)
    return dict(n=len(rows), axes=Counter(r['axis'] for r in rows),
                foot_surface=Counter(r['foot_surface'] for r in rows),
                at_limit=sum(r['last_gap_deg']==0 for r in rows),
                at_limit_last_100ms=sum(r['min_gap_deg']==0 for r in rows),
                metrics_min_median_max={k:np.percentile([r[k] for r in rows],[0,50,100]).tolist()
                    for k in ('last_gap_deg','min_gap_deg','excess_deg','speed_rad_s','applied_Nm')})


def run(mode):
    import re
    require(re.fullmatch('gpu1_u[0-9]+', mode) and os.getenv('G1_RECORD_ACTOR_IMU')=='1', 'mode')
    src = Path.cwd()
    saved = [r for r in map(json.loads, (src/'output'/(mode+'.jsonl')).read_text().splitlines())
             if r['di']=='DOWN']
    require(len(saved)==100 and {r['index'] for r in saved}==set(range(1,101))
            and all(r['model']==mode for r in saved), 'panel')
    with TemporaryDirectory(prefix='g1-down-check-') as tmp:
        for name in ('source', mode, 'after1'):
            (Path(tmp)/name).symlink_to(src/name, target_is_directory=True)
        (Path(tmp)/'output'/mode).mkdir(parents=True)
        os.chdir(tmp)
        try:
            with mp.get_context('fork').Pool(4) as workers:
                rows = workers.map(one, saved, chunksize=1)
        finally:
            os.chdir(src)
    guards = [r for r in rows if r['outcome']=='guard']
    return dict(model=mode, matched=len(rows), outcomes=Counter(r['outcome'] for r in rows),
                exits=Counter(r['cause'] for r in rows if 'cause' in r),
                after_arrival=arrival_summary([r['arrival'] for r in rows if 'arrival' in r]),
                guard=summarize(guards),
                before_first={sign:summarize([r for r in guards if not r['level'] and r['axis'][-1]==sign])
                              for sign in ('+', '-')})


if __name__=='__main__':
    print(json.dumps(run(sys.argv[1]), indent=2, allow_nan=False))
