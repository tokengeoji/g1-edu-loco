# Author: Codex (IIC)
"""Matched 75-tick windows; other gates and the original 38-event denominator are fixed."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows


def evaluate(ticks):
    speed = np.array([float(r['tangent_m_s']) for r in ticks])
    load = np.array([float(r['vertical_load_bw']) for r in ticks])
    margin = np.array([float(r['interior_margin_mm']) for r in ticks])
    share = np.array([float(r['top_load_share']) for r in ticks])
    if len(speed) < 75:
        return {}
    # The ten-tick mean is causal. Every full ten-tick subwindow inside the
    # proposed dwell must pass, including the first ten ticks. No zero-padding.
    bouts = windows(speed, 75)
    loaded = windows(load >= .35, 75).all(1)
    interior = windows(margin >= 15., 75).all(1)
    transfer = windows(share >= .5, 20).all(1)[55:]
    eligible = loaded & interior & transfer
    filters = {'instant060': bouts.max(1) <= .06,
               'mean060': windows(speed, 10).mean(1)}
    filters['mean060'] = windows(filters['mean060'], 66).max(1) <= .06
    filters.update(instant100=bouts.max(1) <= .10, instant120=bouts.max(1) <= .12)
    path_mm = 2 * bouts.sum(1)
    result = {'load_only': bool(loaded.any()), 'interior_only': bool(interior.any()),
              'transfer_only': bool(transfer.any()), 'no_speed_or_distance_gate': bool(eligible.any()), 'original': bool((eligible & filters['instant060']).any())}
    for mode in ('mean060', 'instant100', 'instant120'):
        for cap in (5, 8):
            result[f'{mode}_{cap}mm'] = bool((eligible & filters[mode] & (path_mm <= cap)).any())
    return result


def main():
    root = Path(__file__).resolve().parent
    def key(row):
        return tuple(row[k] for k in ('policy','slot','surface','foot'))
    with gzip.open(root/'support-ticks.csv.gz','rt') as f:
        records = defaultdict(list)
        for r in csv.DictReader(f):
            records[key(r)].append(r)
    output = []
    with (root/'supports.csv').open() as f:
        for r in csv.DictReader(f):
            ticks = records[key(r)]
            assert list(map(lambda t:int(t['tick']),ticks)) == list(range(int(r['start_tick']),int(r['end_tick'])+1))
            passed = evaluate(ticks)
            assert bool(passed.get('original')) == bool(int(r['pass_150ms']))
            output.append(dict(policy=r['policy'], slot=int(r['slot']), surface=r['surface'], foot=int(r['foot']),
                               followed=bool(int(r['followed_by_next_ordered_tread'])), passed=passed))
    res = {}
    for label, rows in [('all',output),('followed',[r for r in output if r['followed']])]:
        counts = Counter()
        for row in rows:
            counts.update(row['passed'])
        res[label]=dict(events=len(rows),passes=dict(counts))
    assert res['followed']['events']==38 and res['followed']['passes']['original']==18
    (root/'speed-replay.json').write_text(json.dumps(dict(summary=res,events=output),indent=2)+'\n')
    print(res)


if __name__ == '__main__':
    main()
