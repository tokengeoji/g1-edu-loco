# Author: Codex
"""Compare frozen U346 corrections with matched starts, with no changes to scoring."""
from collections import Counter
import hashlib
import json
from math import comb
from pathlib import Path
import random
import sys


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def holdout():
    rng = random.Random(291226540)
    rows = []
    for i in range(1, 101):
        distance = round(rng.uniform(.4, .7), 7)
        y = round(rng.uniform(-.1, .1), 7)
        for j, direction in enumerate(['UP', 'DOWN']):
            rows.append(dict(direction=direction, index=i, seed=291226540+2*i+j,
                             dist_to_first_step_m=distance, initial_y_m=y,
                             initial_yaw_deg=0., speed_m_s=.5))
    return dict(seed=291226540, episodes=rows)


def read(path):
    return json.loads(path.read_bytes())


def model(folder):
    p = folder / folder.name
    proof = read(p / 'feedback.json')
    check(proof['feedback_sha256'] == digest(p / 'feedback.onnx'), 'feedback')
    check(proof['recipe_sha256'] == digest(p / 'residual.json'), 'parameters')
    check(digest(p / 'exported/actor.onnx') ==
          '8b38401aa8471e3d0a3f0e74eaa8296fad228e7aeafea6ebf080d810ad5c4b81', 'actor')
    check(digest(p / 'exported/0-depth_encoder.onnx') ==
          '5d3be0cefc8e81e56857f68f6c9efcc697ac7d241f71c9bc10855eef9e39396d', 'encoder')
    return proof['feedback_sha256'], read(p / 'residual.json')['theta']


def summarize(folder, delayed):
    stats = read(folder / 'summary.json')
    geom = read(folder / 'support_geometry.json')
    verified = read(folder / 'verified.json')
    check(verified['verified'] and verified['episodes'] == 200, 'tick audit')
    records = {}
    for line in (folder / 'trials.jsonl').read_text().splitlines():
        r = json.loads(line)
        check((r['speed'], r['rise'], r['go'], r['n'], r['hz'], r['depth'], r['delay']) ==
              (.50, .18, .29, 10, 200, 50, .020), 'profile')
        check(delayed == ('control_delay_ticks' in r), 'latency')
        a = geom['episodes'].get(r['id'])
        ok = bool(a and a['geometry'] and a['landing'] and not a['contact'])
        k = (r['di'], r['index'], r['dist'], r['initial_y_m'], r['seed'])
        check(k not in records, 'duplicate')
        records[k] = (ok, r.get('control_delay_ticks', []))
    out = {}
    for direction in ['UP', 'DOWN']:
        entries = [v for k, v in records.items() if k[0] == direction]
        n, normal, safe = stats[direction]['counts']
        confirmed = sum(v[0] for v in entries)
        check(n == len(entries) == 100 and confirmed == geom['aggregate'][direction]['confirmed'],
              'denominator or geometry')
        out[direction] = dict(normal=normal, basic=safe, strict=confirmed,
                              treads=stats[direction]['treads'], outcomes=stats[direction]['outcomes'])
    return records, out, verified['physics_ticks']


def compare(root, base, test, delayed=False, fresh=False):
    ref, new = root / base, root / test
    h, x = model(ref)
    j, y = model(new)
    check(len(x) == len(y) == 42, 'parameter shape')
    check(all(v == u + (.01 if i in (20, 22) else 0.) for i, (u, v) in enumerate(zip(x, y))),
          'unexpected other correction')
    check(digest(ref / 'after1/hardware.json') == digest(new / 'after1/hardware.json'), 'hardware')
    a, b, _ = summarize(ref, delayed)
    r, s, ticks = summarize(new, delayed)
    check(a.keys() == r.keys(), 'matched starting points')
    if fresh:
        check(read(ref / 'source/matrix_50.json') == read(new / 'source/matrix_50.json') ==
              holdout(), 'holdout starts')
    for k in a:
        m = min(len(a[k][1]), len(r[k][1]))
        check(a[k][1][:m] == r[k][1][:m], 'paired delay')
    for di in ['UP', 'DOWN']:
        outcomes = Counter((a[k][0], r[k][0]) for k in a if k[0] == di)
        won, lost = outcomes[False, True], outcomes[True, False]
        n = won + lost
        p = min(1., 2*sum(comb(n, i) for i in range(min(won, lost)+1))/2**n)
        s[di].update(gained=won, lost=lost, kept=outcomes[True, True], exact_mcnemar=p)
    return dict(baseline=b, candidate=s, candidate_ticks=ticks, graphs=[h, j])


if __name__ == '__main__':
    root = Path(sys.argv[1])
    report = dict(
        fixed=compare(root, 'gpu1_physxfit_200', 'gpu1_f200b_ankle10_first3'),
        holdout=compare(root, 'gpu1_f200b_hold29_reference',
                        'gpu1_f200b_hold29_ankle10_first3', fresh=True),
        delay=compare(root, 'gpu1_physxfit_200_cmdlag',
                      'gpu1_f200b_delay29_ankle10_first3', delayed=True))
    check(len({tuple(v['graphs']) for v in report.values()}) == 1, 'policy drift')
    print(json.dumps(report, indent=2, allow_nan=False))
