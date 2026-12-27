"""Score a change to only the time term. Offline, no simulator or configuration writes."""
import json
import math
from pathlib import Path
import sys

DT = .02
TIME = .004
LOW, HIGH = .45-1.e-6, .55+1.e-6


def extra_cost(vx, cmd):
    """Nonnegative amount to subtract at a moving decision. Standstill is unchanged."""
    return TIME * max(0., (vx-cmd)/cmd) if cmd > 0 else 0.


def per_metre(vx, cmd, candidate=False):
    # Constant world velocity, straight travel, no lateral/yaw error or other costs.
    tracking = -.01 * math.expm1(-((vx-cmd)/.5)**2)
    return (TIME + tracking + (extra_cost(vx, cmd) if candidate else 0.)) / (DT*vx)


def components(a):
    n = a['decisions']
    if n == 0:
        return (0, 0., 0., 0.)
    return (n, n*a['mean_cmd_m_s'], n*a['mean_vx_m_s'], n*a['mae_m_s'])


def summarize(t, lanes):
    n, cmd, vx, err = t
    if not n:
        return None
    pos, neg = (err+vx-cmd)/2, (err-vx+cmd)/2
    if not (n > 0 and LOW <= cmd/n <= HIGH and min(pos,neg) >= -1.e-8):
        raise ValueError('speed moments')
    return dict(decisions=n, command=cmd/n, vx=vx/n, mae=err/n, positive_mean=pos/n,
                shortfall_mean=neg/n, extra_cost_per_lane=[TIME*pos/lanes/c for c in (HIGH, LOW)])


def block(rows):
    moving, flat = [], []
    for row in rows:
        band, = row['entry']['speed_bands']
        if (band['bounds_m_s'] != [.45,.55] or row['transitions'] != 420*288
                or not math.isclose(row['reward_sums']['time'], -TIME*row['transitions'], abs_tol=1.e-6)):
            raise ValueError('time cost or speed band')
        moving.append(components(row['speed_tracking']['0.45-0.55']))
        flat.append(components(row['flat_speed']))
        if not 0 <= flat[-1][0] <= moving[-1][0] <= row['transitions']:
            raise ValueError('moving subset')
    total = list(map(math.fsum,zip(*moving)))
    landed = list(map(math.fsum,zip(*flat)))
    before = [x-y for x,y in zip(total,landed)]
    lanes = 288*len(rows)
    return dict(first=rows[0]['update'],last=rows[-1]['update'],
                time_cost_per_lane=TIME*420,
                track_xy_cost_per_lane=-math.fsum(r['reward_sums']['track_xy'] for r in rows)/lanes,
                moving=summarize(total,lanes), before_arrival=summarize(before,lanes),
                after_arrival=summarize(landed,lanes))


def completed(records):
    """Fixed 0.50 m/s landing only. Contrast tick-wise excess with excess of the trial average."""
    rows = [r for r in records if r['outcome'] == 'complete']
    if not rows:
        return dict(n=0)
    if not all(r['speed']==.5 and r['flat_ticks']>0 and r['arrive'] is not None for r in rows):
        raise ValueError('completed landing')
    ticks = sum(r['flat_ticks'] for r in rows)
    bias = [r['vflat']-.5*r['flat_ticks'] for r in rows]
    positive = math.fsum((r['vmae']+b)/2 for r,b in zip(rows,bias))
    persistent = math.fsum(max(0.,b) for b in bias)
    if persistent > positive + 1.e-7:
        raise ValueError('positive part')
    halves = []
    # Equal-sized groups. Drop the median trial if the count is odd.
    size = len(rows)//2
    if size:
        ordered = sorted(rows, key=lambda r:r['vflat']/r['flat_ticks'])
        for group in (ordered[:size], ordered[-size:]):
            amount = TIME*sum(r['flat_ticks'] for r in group)/size
            delta = TIME*sum(r['vmae']+r['vflat']-.5*r['flat_ticks'] for r in group)/size
            halves.append(dict(n=size, vx=math.fsum(r['vflat']/r['flat_ticks'] for r in group)/size,
                               time_cost=amount, proposed_cost=amount+delta))
    return dict(n=len(rows),decisions=ticks,vx=.5+math.fsum(bias)/ticks,
                over_command=sum(b>0 for b in bias), extra_cost=TIME*positive/.5/len(rows),
                cost_from_trial_mean=TIME*persistent/.5/len(rows), slow_fast=halves)


def run(gpu,end):
    start = (336,307)[gpu]
    results = []
    for u in range(350,end+1,50):
        folder, = [p for p in (d/f'gpu{gpu}_u{u}' for d in (Path('boundary'),Path('prior/checkpoints')))
                   if p.is_dir()]
        source = folder/f'after{gpu}'
        rows = []
        for i in range(max(u-49,start),u+1):
            row = json.loads((source/f'update-{i:06d}.json').read_text())
            if row['update'] != i:
                raise ValueError('update')
            rows.append(row)
        trials = list(map(json.loads,(folder/'trials.jsonl').read_text().splitlines()))
        if len(set(r['id'] for r in trials)) != 200:
            raise ValueError('test size')
        results.append(dict(train=block(rows),fixed_arrival={
            d:completed(r for r in trials if r['di']==d) for d in ('UP','DOWN')}))
    return results


if __name__ == '__main__':
    print(json.dumps(run(*map(int,sys.argv[1:])), indent=2,allow_nan=False))
