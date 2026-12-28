"""Pool counts for completed episodes over a consecutive 50-update GPU 1 interval."""
from collections import Counter
from pathlib import Path
from statistics import fmean
import json
import math
import sys

from verify_ticks import require


def pool(directions, levels=10):
    require(levels in (4,10), 'unsupported course length')
    stages = [0] * (levels+3)
    failures = Counter()
    for d in directions:
        n = d['episodes']
        rates = d['pass_rates']
        require(len(rates) == levels, 'tread count')
        raw = [p * n for p in rates]
        require(all(math.isclose(c, round(c), rel_tol=0, abs_tol=1e-6) for c in raw),
                'pass counter not recoverable')
        counts = [n] + list(map(round, raw)) + [d['arrivals'], d['completions']]
        require(all(a >= b >= 0 for a, b in zip(counts, counts[1:])), 'non-monotone stage counts')
        require(sum(d['failures'].values()) + counts[-1] == n, 'unclassified training episode')
        stages = [a + b for a, b in zip(stages, counts)]
        failures.update(d['failures'])
    return dict(episodes=stages[0], pass_counts=stages[1:-2], arrivals=stages[-2],
                completions=stages[-1], failures=dict(failures),
                losses=[a-b for a, b in zip(stages, stages[1:])],
                conditional_pct=[100*b/a if a else None for a, b in zip(stages, stages[1:])],
                of_all_pct=[100*b/stages[0] if stages[0] else None for b in stages[1:]])


def read(root, n):
    folder = root / f'gpu1_u{n}' / 'after1'
    rows = []
    for i in range(n - 49, n + 1):
        data = json.loads((folder / f'update-{i:06}.json').read_text())
        require(data['update'] == i and set(data['directions']) == {'up', 'down'}, 'identity')
        rows.append(data)
    out = dict(start=n - 49, end=n)
    for name in ('up', 'down'):
        out[name] = pool([r['directions'][name] for r in rows])
    out['means'] = {k: fmean(r[k] for r in rows)
                    for k in ('ratio_clip_fraction', 'post_update_exact_kl', 'mean_action_std',
                              'anchor_raw_action_rmse_after', 'explained_variance',
                              'entropy', 'value_loss', 'learning_rate', 'critic_lr',
                              'target_kl', 'transitions_per_second')}
    return out


if __name__ == '__main__':
    print(json.dumps([read(Path(sys.argv[1]), int(n)) for n in sys.argv[2:]], indent=2, allow_nan=False))
