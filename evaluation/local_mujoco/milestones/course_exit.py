"""Terminal count bounds for PPO, plus a separate check of fixed-policy exit coordinates."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from interval_change import pool
from verify_ticks import require


def overlap(size, exits, other):
    """The events being intersected are failures. All sizes exclude successful episodes."""
    require(0 <= exits <= size and 0 <= other <= size, 'inconsistent failure totals')
    return [max(0, exits + other - size), min(exits, other)]


def terminal_bounds(rows):
    data = pool(rows)
    reached = [0]*10
    gaps = [0]*10
    bounds = {k: [0, 0] for k in ('before_ten', 'touched_ten_but_incomplete',
                                  'stopped_after_six_to_nine', 'after_ten')}
    for row in rows:
        n = row['episodes']
        done = row['completions']
        lost = n - done
        exits = row['failures']['course_exit']
        require(sum(row['failures'].values()) == lost, 'all terminations must be accounted for')
        p = pool([row])['pass_counts']
        require(len(row['reach_rates']) == 10, 'requires individual load counts')
        r = []
        for i, f in enumerate(row['reach_rates']):
            x = f*n
            require(abs(x-round(x)) <= 1.e-6 and 0 <= p[i] <= round(x) <= n,
                    'inconsistent tread contact count')
            r.append(round(x))
            reached[i] += r[i]
            gaps[i] += r[i] - p[i]
        events = dict(before_ten=n-p[9], touched_ten_but_incomplete=r[9]-p[9],
                      stopped_after_six_to_nine=p[5]-p[9], after_ten=p[9]-done)
        for name, size in events.items():
            pair = overlap(lost, exits, size)
            bounds[name] = [v+w for v, w in zip(bounds[name], pair)]
    return dict(episodes=data['episodes'], complete=data['completions'],
                exits=data['failures']['course_exit'], load_seen=reached,
                sequential=data['pass_counts'], loaded_without_sequence=gaps,
                given_load_pct=[100*a/b if b else None for a, b in zip(data['pass_counts'], reached)],
                exit_overlap_bounds=bounds, stopped_after_counts=data['losses'])


def training(root, end):
    values = []
    for i in range(end-49, end+1):
        row = json.loads((root/f'gpu1_u{end}/after1/update-{i:06d}.json').read_text())
        require(row['update'] == i and set(row['directions']) == {'up','down'}, 'update identity')
        values.append(row['directions'])
    return {k: terminal_bounds([r[k] for r in values]) for k in ('up','down')}


def classify(z, trial):
    pose = z['pose']
    require(np.isfinite(pose).all() and len(pose)==trial['steps'], 'exit pose')
    # Torso, left ankle roll and right ankle roll origins.
    x = pose[:, [0,4,7]]
    y = pose[:, [1,5,8]]
    outside = {'back': (x<0).any(1), 'front': (x>1+trial['n']*trial['go']+2.5).any(1),
               'side': (abs(y)>=.65).any(1)}
    c = z['contacts']
    ids = list(z['body_names'])
    feet = [ids.index(k+'_ankle_roll_link') for k in ('left','right')]
    floor = list(z['geom_names']).index('iic_floor_col')
    ticks = c[(c[:,2]==floor) & np.isin(c[:,1], feet), 0].astype(int)
    outside['floor'] = np.isin(np.arange(1, len(x)+1), ticks)
    stop = np.flatnonzero(np.logical_or.reduce(list(outside.values())))
    require(stop.tolist()==[trial['steps']-1], 'exit condition must first occur at final tick')
    return '+'.join(k for k, v in outside.items() if v[-1])


def fixed(folder):
    rows = {r['id']: r for r in map(json.loads, open(folder/'trials.jsonl'))}
    require(len(rows)==200 and all(v['model']==folder.name for v in rows.values()), 'fixed policy')
    result = {k: dict(cause=Counter(), level=Counter(), passed_ten=0, before_ten=0)
              for k in ('UP','DOWN')}
    keys = {k for k,v in rows.items() if v['outcome']=='exit'}
    with tarfile.open(folder/'traces.tar') as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith('.npz'):
                continue
            k = Path(m.name).stem
            v = rows[k]
            if v['outcome']!='exit':
                continue
            keys.remove(k)
            block = tar.extractfile(m).read()
            require(hashlib.sha256(block).hexdigest()==v['sha256'], 'fixed physics trace')
            with np.load(io.BytesIO(block), allow_pickle=False) as z:
                label = classify(z, v)
            group = result[v['di']]
            group['cause'][label] += 1
            group['level'][str(v['level'])] += 1
            group['passed_ten' if v['level']==10 else 'before_ten'] += 1
    require(not keys, 'missing fixed exit trajectories')
    return result


if __name__=='__main__':
    folder, end = Path(sys.argv[1]), int(sys.argv[2])
    require(end >= 1100 and end%50==0, 'GPU 1 ten-step intervals')
    report = dict(training={n:training(folder, n) for n in range(end-100,end+1,50)},
                  fixed={end:fixed(folder/f'gpu1_u{end}')})
    print(json.dumps(report, indent=2, allow_nan=False))
