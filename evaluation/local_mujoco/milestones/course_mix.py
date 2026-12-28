"""Separate the fixed four-step course mix from the share of terminating episodes."""
import json
import sys
from collections import Counter
from pathlib import Path
from episode_rewards import terminated, require
from interval_change import pool
from course_exit import overlap


def fourth(data):
    """For episodes passing three but missing four, bound exit and load intersections."""
    seen = 0
    bounds = {k: [0, 0] for k in ('exit', 'no_load', 'no_load_and_exit')}
    for row in data:
        n = row['episodes']
        third, last = pool([row], 4)['pass_counts'][-2:]
        require(len(row['reach_rates']) == 4, 'four load rates')
        x = n * row['reach_rates'][3]
        reached = round(x)
        require(abs(x-reached) <= 1.e-6 and last <= reached <= n, 'fourth load count')
        seen += reached
        missed = third - last
        failed = n - row['completions']
        exits = row['failures'].get('course_exit', 0)
        # Everyone with sequential support had some load. Exclude them for this bound.
        without = overlap(n-last, n-reached, missed)
        exiting = overlap(failed, exits, missed)
        both = [max(0, without[0]+exiting[0]-missed), min(without[1],exiting[1])]
        for k, pair in zip(('exit','no_load','no_load_and_exit'), (exiting,without,both)):
            bounds[k] = [a+b for a,b in zip(bounds[k],pair)]
    return dict(load_seen=seen, missed_fourth_bounds=bounds)


def block(end):
    root, = [d for d in (p/f'gpu0_u{end}'/'after0' for p in map(Path,['prior/checkpoints','boundary']))
             if d.is_dir()]
    mix = {}
    for i in range(end-49,end+1):
        r = json.loads((root/f'update-{i:06d}.json').read_text())
        terms = r['by_course']
        require(r['update']==i and r['courses']['steps']==4 and len(terms)==6, 'course mix')
        for name, d in terms.items():
            require(d['transitions']==420*d['lanes'], 'lane allocation')
            mix.setdefault(name,[]).append(d)
        for direction in ('up','down'):
            pooled = sum((terminated(d,4) for k,d in terms.items() if k.endswith('-'+direction)),Counter())
            require(pooled==terminated(r['directions'][direction],4), 'directional ledger')
    out = {}
    for name, data in mix.items():
        lanes, = {d['lanes'] for d in data}
        require(len(data)==50, 'partial course window')
        out[name] = dict(lanes=lanes, **pool(data,4), fourth=fourth(data))
    return out


def delta(before, after, direction):
    keys = [k for k in before if k.endswith('-'+direction)]
    def shares(a):
        return {k:a[k]['episodes']/sum(a[j]['episodes'] for j in keys) for k in keys}
    w0,w1 = shares(before),shares(after)
    change = {}
    for k in keys:
        a,b = [window[k]['of_all_pct'][-1] for window in (before,after)]
        change[k] = dict(rate_pp=(w1[k]+w0[k])*(b-a)/2,
                         composition_pp=(w1[k]-w0[k])*(b+a)/2)
    return change


if __name__=='__main__':
    end = int(sys.argv[1])
    windows = {i:block(i) for i in range(400,end+1,50)}
    parts = {d:delta(windows[end-50],windows[end],d) for d in ('up','down')}
    print(json.dumps(dict(windows=windows,change=parts),indent=2,allow_nan=False))
