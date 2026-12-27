"""Measure lane variability when the ten trainable gains cannot affect a step."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def objective(values):
    assert values.shape == (7, 4) and np.isfinite(values).all()
    up = values[:, ::2]
    return up.mean(1) + .22 * up.min(1) + .20 * values[:, 1::2].mean(1)


def compare(scores, first):
    """Hypothetical reranking only. Never use a failure label as controller input."""
    assert scores.shape == first.shape == (2, 7, 4)
    assert np.isfinite(first).all()
    # Rows are the two engines. Columns are fixed starting conditions.
    inactive = (first >= .531).all(1)
    all_off = inactive.all(0)
    lower = np.minimum(*scores)
    adjusted = scores.copy()
    for k in range(2):
        for i in range(4):
            if inactive[k, i]:
                adjusted[k, :, i] = scores[k, :, i].mean()
    ranking = np.argsort(-objective(lower), kind='stable')[:3]
    alt = np.argsort(-objective(np.minimum(*adjusted)), kind='stable')[:3]
    return dict(no_signal=bool(all_off.all()),
                switched=bool(ranking[0] != alt[0]),
                changed_top_three=bool((ranking != alt).any()),
                passive_effect=bool(np.ptp(objective(lower)) > 1.e-8 and all_off.all()),
                down_winner_change=bool(all_off[1::2].all() and
                                        ranking[0] != np.argmax(objective(lower * np.array([1, 0, 1, 0])))))


def measure(u, state):
    p = state.parent / f'u{u:06d}'
    m = Path('paired/output') / p.name
    a = read(state)
    assert a['update'] == u and u > 100
    assert digest(state) == read(Path('physx/search/verified') / state.name)['sha256']
    v = read(m / 'verified.json')
    b = read(m / 'result.json')
    assert digest(m / 'result.json') == a['paired']['result'] == v['result'] and v['verified']
    assert digest(m / 'rollouts.jsonl') == b['records']
    pop = np.array(a['pop'])
    assert pop.shape == (7, 42)
    assert not np.ptp(pop[:, :10], axis=0).any() and not np.ptp(pop[:, 20:], axis=0).any()
    scores = np.array([a['scores'], b['score']])
    safe = np.array([a['safe'], b['safe']], dtype=bool)
    assert scores.shape == safe.shape == (2, 7, 4)

    d = np.full_like(scores, np.nan, dtype=float)
    for group in range(2):
        folder = p / f'pair{group}'
        hashes = read(folder / 'summary.json')['archives']
        f = folder / min(hashes)
        assert digest(f) == hashes[f.name]
        with np.load(f, allow_pickle=False) as z:
            assert z['ctrl_tick'][0] == 0
            means = z['ctrl_depth_mean'][0]
            np.testing.assert_allclose(means, z['ctrl_depth'][0].mean(axis=(-2,-1)).reshape(-1), rtol=0, atol=1.e-6)
        ep = read(folder / 'verified.json')['episodes']
        assert len(ep) == len(means) == 14
        for i, (row, val) in enumerate(zip(ep, means)):
            slot = a['assignment'][4 * (i // 2)]
            case = 2 * group + i % 2
            assert row['id'] == f"{a['starts'][case]['direction']}_u{u:06d}p{slot:02d}x{case}"
            assert row['safe'] == safe[0, slot, case]
            d[0, slot, case] = val
    for line in (m / 'rollouts.jsonl').read_text().splitlines():
        row = json.loads(line)
        slot, case = row['slot'], row['case']
        path = m / (row['record']['id'] + '.control')
        assert path.parent == m and digest(path) == row['inputs']
        with np.load(path, allow_pickle=False) as z:
            obs = z['inputs']
            assert obs.shape[1] == 62 and np.all(obs[:, -3] == obs[0, -4])
            d[1, slot, case] = obs[0, -3]
        assert row['safe'] == safe[1, slot, case]
    rated = scores.copy()
    if u>150:
        np.testing.assert_array_equal(a['selection_first_depth'], d[0])
        for k in range(4):
            if (d[0,:,k]>=.531).all():
                rated[0,:,k] = scores[0,:,k].mean()
    np.testing.assert_allclose(objective(np.minimum(*rated)), a['objectives'], rtol=0, atol=1.e-11)
    return scores, safe, d


def summary(lo, hi):
    assert 100 < lo <= hi
    registry = read(Path('physx/search/registry.json'))
    frames = [measure(u, Path(registry[str(u)])) for u in range(lo, hi + 1)]
    a = [compare(s, d) for s, _, d in frames]
    out = dict(first=lo, last=hi, updates=len(a))
    out.update({k:sum(v[k] for v in a) for k in a[0]})
    for engine, tag in enumerate(('physx', 'mujoco')):
        out[tag] = {}
        for ix, direction in enumerate(('UP','DOWN')):
            off, split, active = [], 0, 0
            for s, safe, d in frames:
                for i in (ix, ix+2):
                    flags = d[engine, :, i] >= .531
                    if flags.all():
                        off.append((float(np.ptp(s[engine, :, i])), bool(np.ptp(safe[engine, :, i].astype(int)))))
                    elif flags.any():
                        split += 1
                    else:
                        active += 1
            out[tag][direction] = dict(conditions=2*len(a), inactive=len(off), active=active, split=split,
                inactive_score_spread=sum(s>1.e-8 for s, _ in off),
                inactive_safe_disagreement=sum(b for _, b in off),
                max_inactive_score_range=max([s for s, _ in off], default=None))
    return out


if __name__ == '__main__':
    print(json.dumps(summary(*map(int, sys.argv[1:])), indent=2, allow_nan=False))
