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
                                  'stopped_after_six_to_nine', 'after_ten', 'after_arrival')}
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
                      stopped_after_six_to_nine=p[5]-p[9], after_ten=p[9]-done,
                      after_arrival=row['arrivals']-done)
        for name, size in events.items():
            pair = overlap(lost, exits, size)
            bounds[name] = [v+w for v, w in zip(bounds[name], pair)]
    return dict(episodes=data['episodes'], complete=data['completions'], arrivals=data['arrivals'],
                exits=data['failures']['course_exit'], load_seen=reached,
                sequential=data['pass_counts'], loaded_without_sequence=gaps,
                given_load_pct=[100*a/b if b else None for a, b in zip(data['pass_counts'], reached)],
                exit_overlap_bounds=bounds, stopped_after_counts=data['losses'])


def arrival_change(previous, current):
    """Split change in P(complete) = P(arrive) * P(complete | arrive) symmetrically."""
    if not previous['arrivals'] or not current['arrivals']:
        return None
    a, b = [r['arrivals']/r['episodes'] for r in (previous, current)]
    x, y = [r['complete']/r['arrivals'] for r in (previous, current)]
    return dict(arrival_pp=50*(b-a)*(x+y), after_arrival_pp=50*(y-x)*(a+b),
                total_pp=100*(b*y-a*x))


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


def arrival_exit(z, trial, label):
    """Coordinates are torso and ankle-roll link origins, in world metres."""
    p = z['pose']
    i = round(trial['arrive']*trial['hz'])-1
    require(0 <= i < len(p)-1 and len(trial['passed']) == 10, 'arrival time')
    require(abs(p[i,0]-trial['origin']) < 1.e-5, 'arrival position')
    sign = p[-1,[1,5,8]]
    crossing = [k + ('+' if y>0 else '-') for y,k in zip(sign,('torso','L','R')) if abs(y)>=.65]
    require(bool(crossing) == ('side' in label), 'side exit')
    events = {'start':0, 'arrive':i, 'end':len(p)-1}
    for j in (3, 6, 8, 9, 10):
        events[str(j)] = round(trial['passed'][j-1]*trial['hz'])-1
        require(0 <= events[str(j)] <= i, 'support time')
    return dict(crossing=','.join(crossing) or label, both=all(trial['both']),
                dx=trial['flat_m'], y={k:float(p[t,1]) for k,t in events.items()})


def arrival_summary(group):
    if not group:
        return dict(count=0)
    return dict(count=len(group), crossing=Counter(x['crossing'] for x in group),
                both=sum(x['both'] for x in group),
                flat_dx_m=np.percentile([x['dx'] for x in group],[0,50,100]).tolist(),
                torso_y_m={k:np.percentile([x['y'][k] for x in group],[0,50,100]).tolist()
                           for k in group[0]['y']})


def support_samples(z, detail):
    """One sample per completed same-foot support, before any terminal guard."""
    t = np.asarray(detail['ticks'],dtype=int)-1
    require(len(t) == len(detail['seq']) and (t>=0).all(), 'support index')
    torso = z['pose'][t,1]
    root = z['root'][t]
    w,x,y,zq = root[:,3:7].T
    require(np.allclose(w*w+x*x+y*y+zq*zq,1.,atol=1.e-6), 'root rotation')
    yaw = np.rad2deg(np.arctan2(2*(w*zq+x*y), 1-2*(y*y+zq*zq)))
    return np.column_stack((torso,root[:,8],yaw))


def by_first_foot(rows):
    # Later treads are conditional on having reached them.
    out = {}
    for first in sorted({f for f,_ in rows}):
        group = [samples for f,samples in rows if f==first]
        report = {}
        for i in range(10):
            values = [s[i] for s in group if i < len(s)]
            if values:
                y,vy,yaw = np.median(values,axis=0).tolist()
                report[i+1] = dict(n=len(values),torso_y_m=y,base_vy_m_s=vy,base_yaw_deg=yaw)
        out[first] = report
    return out


def fixed(folder):
    rows = {r['id']: r for r in map(json.loads, open(folder/'trials.jsonl'))}
    require(len(rows)==200 and all(v['model']==folder.name for v in rows.values()), 'fixed policy')
    result = {k: dict(cause=Counter(), level=Counter(), passed_ten=0, before_ten=0)
              for k in ('UP','DOWN')}
    landed = {'UP':[], 'DOWN':[]}
    down = {r['id']:r for r in map(json.loads,open(folder/'details.jsonl')) if r['di']=='DOWN'}
    require(len(down)==100, 'descent records')
    samples = []
    keys = {k for k,v in rows.items() if v['outcome']=='exit'}
    with tarfile.open(folder/'traces.tar') as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith('.npz'):
                continue
            k = Path(m.name).stem
            v = rows[k]
            if k not in down and v['outcome']!='exit':
                continue
            block = tar.extractfile(m).read()
            require(hashlib.sha256(block).hexdigest()==v['sha256'], 'fixed physics trace')
            with np.load(io.BytesIO(block), allow_pickle=False) as z:
                if k in down:
                    detail = down.pop(k)
                    if detail['seq']:
                        samples.append((detail['seq'][0], support_samples(z, detail)))
                if v['outcome']!='exit':
                    continue
                keys.remove(k)
                label = classify(z, v)
                if v['arrive'] is not None:
                    landed[v['di']].append(arrival_exit(z, v, label))
            group = result[v['di']]
            group['cause'][label] += 1
            group['level'][str(v['level'])] += 1
            group['passed_ten' if v['level']==10 else 'before_ten'] += 1
    require(not keys and not down, 'missing fixed trajectories')
    result['DOWN']['by_first_foot'] = by_first_foot(samples)
    for k, group in landed.items():
        result[k]['exit_after_arrival'] = arrival_summary(group)
    return result


if __name__=='__main__':
    folder, end = Path(sys.argv[1]), int(sys.argv[2])
    require(end >= 1100 and end%50==0, 'GPU 1 ten-step intervals')
    report = dict(training={n:training(folder, n) for n in range(end-100,end+1,50)},
                  fixed={end:fixed(folder/f'gpu1_u{end}')})
    report['change_vs_previous'] = {
        d:arrival_change(report['training'][end-50][d], report['training'][end][d])
        for d in ('up','down')}
    print(json.dumps(report, indent=2, allow_nan=False))
