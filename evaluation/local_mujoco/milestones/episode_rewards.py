"""Reconcile task rewards with terminal snapshots and partial runs at reset."""
from collections import Counter
from pathlib import Path
import json
import math
import sys


def require(ok, info):
    if not ok:
        raise ValueError(info)


def exact(value):
    require(math.isclose(value, round(value), rel_tol=0, abs_tol=1e-7), value)
    return round(value)


def terminated(d, levels):
    n, wins, arrivals = d['episodes'], d['completions'], d['arrivals']
    failures = d['failures']
    require(n == sum(failures.values())+wins and min(failures.values()) >= 0, 'endings')
    steps = [exact(rate*n) if n else 0 for rate in d['pass_rates']]
    require(len(steps) == levels and n >= steps[0] >= steps[-1] >= arrivals >= wins >= 0
            and steps == sorted(steps, reverse=True), 'ordered levels')
    t = failures['deadline']
    require(d['edge_violations'] <= d['tread_supports'], 'edge count')
    return Counter(episodes=n, completions=wins, deadlines=t, fatal=n-wins-t,
                   steps=sum(steps), arrivals=arrivals, exits=failures.get('course_exit', 0),
                   falls=failures.get('fall', 0), edge_samples=d['edge_violations'],
                   support_samples=d['tread_supports'], decisions=d['transitions'])


def task(t):
    return 1.5*t['steps']+4*t['arrivals']+1.5*t['completions']-10*t['fatal']-2*t['deadlines']


def per_direction(t, levels):
    n, wins = t['episodes'], t['completions']
    loss = n-wins
    require(n > 0, 'no terminal samples')
    return dict(t, completion_pct=100*wins/n, mean_task=task(t)/n,
                mean_task_failed=(task(t)-(1.5*levels+5.5)*wins)/loss if loss else None,
                failed_steps=(t['steps']-levels*wins)/loss if loss else None,
                failed_arrival_fraction=(t['arrivals']-wins)/loss if loss else None,
                edge_pct=100*t['edge_samples']/t['support_samples'] if t['support_samples'] else None,
                edge_cost_per_lane_window=-.08*t['edge_samples']*420/t['decisions'])


def account(records, levels):
    """The first snapshot must start at reset. Do not infer zero carry at a 50 boundary."""
    require(len(records) > 0 and records[0]['start_tick'] == 0, 'start from reset')
    step = arrival = prior_tick = 0
    u = records[0]['update']-1
    blocks = []
    for r in records:
        require(r['update'] == u+1, 'missing or duplicate update')
        u += 1
        if not blocks or (u-1) % 50 == 0:
            opening = 1.5*step+4*arrival
            resets, counts = [], dict(up=Counter(), down=Counter())
            block = dict(first=u, opening=opening, resets=resets, paid=0., closed=0., all_rewards=0.)
            blocks.append(block)
        if r['start_tick'] == 0:
            resets.append(dict(at=u, steps=step, arrivals=arrival))
            step = arrival = 0
        else:
            require(r['start_tick'] == prior_tick, 'clock gap')
        prior_tick = r['end_tick']
        require(r['courses']['steps'] == levels and r['lanes'] == 288, 'course')
        tot = Counter()
        for name, out in counts.items():
            row = terminated(r['directions'][name], levels)
            require(row['decisions'] == 144*420, 'direction decision count')
            tot.update(row)
            out.update(row)
        s = r['reward_sums']
        require(s['standing'] == 0. and s['failure'] == -10*tot['fatal']
                and s['flat_walk'] == 1.5*tot['completions']
                and s['flat_timeout']+s['unfinished'] == -2*tot['deadlines'], 'terminal pay')
        require(math.isclose(s['edge_penetration'], -.08*tot['edge_samples'], abs_tol=1e-7), 'edge pay')
        require(math.isclose(sum(s.values())/288, r['reward_per_lane_window'], abs_tol=1e-6), 'ledger')
        require(s['step'] >= 0 and s['destination'] >= 0, 'negative progress')
        step += exact(s['step']/1.5)-tot['steps']
        arrival += exact(s['destination']/4)-tot['arrivals']
        require(0 <= levels*arrival <= step <= levels*288, ('carry', u, step, arrival))
        block['all_rewards'] += sum(s.values())
        block['paid'] += sum(s[k] for k in ('step', 'destination', 'failure', 'flat_walk', 'flat_timeout', 'unfinished'))
        block['closed'] += task(tot)
        if u % 50 == 0 or r is records[-1]:
            reset_sum = sum(1.5*t['steps']+4*t['arrivals'] for t in resets)
            end = 1.5*step+4*arrival
            require(block['paid']-block['closed'] == end+reset_sum-opening, 'reconciliation')
            windows = 288*(u+1-block['first'])
            block.update(last=u, end_steps=step, end_arrivals=arrival, reset_subtotal=reset_sum,
                         carry_difference_per_lane=(block['paid']-block['closed'])/windows,
                         mean_lane_reward=block['all_rewards']/windows,
                         mean_lane_paid_task=block['paid']/windows,
                         mean_lane_closed_task=block['closed']/windows,
                         directions={k: per_direction(v, levels) for k,v in counts.items()})
    return blocks


def run(root, gpu, stop):
    # First reset under the flat-walk variant with both deadline costs recorded.
    start = (336, 307)[gpu]
    lookup = {}
    for directory in ('prior/checkpoints', 'boundary'):
        for p in (root/directory).glob(f'gpu{gpu}_u*/after{gpu}/update-*.json'):
            u = int(p.stem.split('-')[-1])
            if start <= u <= stop:
                obj = json.loads(p.read_text())
                require(u == obj['update'] and lookup.setdefault(u, obj) == obj, p.name)
    return account([lookup[u] for u in range(start, stop+1)], (4, 10)[gpu])


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('episode_rewards.py MILESTONES GPU LAST_UPDATE')
    base, gpu, end = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    require(gpu in (0,1) and end % 50 == 0, 'GPU or update')
    print(json.dumps(run(base, gpu, end), indent=2, allow_nan=False))
