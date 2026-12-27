"""Measure the first inter-lane difference when the candidates' variable gains are inactive."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def span(x):
    return float(np.max(np.ptp(x.astype(np.float64), axis=0)))


def initial(folder, safe, parity):
    table = read(folder / 'summary.json')['archives']
    f = folder / min(table)
    assert hashlib.sha256(f.read_bytes()).hexdigest() == table[f.name]
    meta = read(folder / 'meta.json')
    lateral = np.asarray(meta['lanes'])
    assert len(lateral) == 14
    with np.load(f, allow_pickle=False) as z:
        assert z['ctrl_tick'][0] == 0 and z['tick'][0] == 1
        means = z['ctrl_depth_mean'][0]
        for i in (0, 1):
            ix = slice(i, None, 2)
            if not (means[ix] >= .531).all():
                continue
            root = z['init_root'][0, ix].astype(np.float64)
            root[:, 1] -= lateral[ix]
            entry = dict(root=span(root), y=span(root[:, 1]), velocity=span(root[:, 7:]),
                         q=span(z['init_q'][0, ix]), dq=span(z['init_dq'][0, ix]),
                         foot_velocity=span(z['init_foot_vel'][0, ix]),
                         image=span(z['ctrl_depth'][0, ix]), proprio=span(z['ctrl_body'][0, ix]),
                         action=span(z['ctrl_action'][0, ix]),
                         first_pd_target=span(z['applied'][0, ix]), first_q=span(z['q'][0, ix]),
                         first_dq=span(z['dq'][0, ix]), first_torque=span(z['torque'][0, ix]))
            # Restrict evolution to the common first second, prior to any rollout reset.
            idx = np.flatnonzero(z['tick'] <= 200)
            k = np.flatnonzero(z['ctrl_tick'] < 200)
            assert len(idx) == 200 and len(k) == 50
            if z['active'][idx, ix].all():
                for key, ticks, pos in [('q', z['tick'], idx), ('ctrl_action', z['ctrl_tick'], k)]:
                    delta = np.ptp(z[key][pos, ix].astype(np.float64), axis=1).max(axis=1)
                    entry[key+'_max_1s'] = float(delta.max())
                    for tol, label in ((0., 'any'), (.001, 'over_0_001')):
                        at = np.flatnonzero(delta > tol)
                        if len(at):
                            entry[key+'_first_'+label] = int(ticks[pos[at[0]]])
            yield (i, bool(np.ptp(safe[:, parity+i].astype(int))), entry)


def measure(lo, hi):
    assert 101 <= lo <= hi
    reg = read(Path('physx/search/registry.json'))
    trials = [[], []]
    for u in range(lo, hi+1):
        p = Path(reg[str(u)])
        assert hashlib.sha256(p.read_bytes()).hexdigest() == read(Path('physx/search/verified') / p.name)['sha256']
        state = read(p)
        pop = np.asarray(state['pop'])
        assert not np.ptp(pop[:, :10], axis=0).any() and not np.ptp(pop[:, 20:], axis=0).any()
        for pair in (0, 1):
            folder = p.parent / f'u{u:06d}' / f'pair{pair}'
            for direction, mixed, entry in initial(folder, np.asarray(state['safe']), 2 * pair):
                trials[direction].append((mixed, entry))
    output = dict(first=lo, last=hi)
    for di, cases in zip(('UP', 'DOWN'), trials):
        report = dict(inactive=len(cases), mixed=sum(x for x, _ in cases))
        for key in sorted({k for _, r in cases for k in r}):
            values = [r[key] for _, r in cases if key in r]
            report[key] = dict(n=len(values), nonzero=sum(v>0 for v in values),
                               minimum=min(values), median=float(np.median(values)), maximum=max(values))
        output[di] = report
    return output


if __name__ == '__main__':
    print(json.dumps(measure(*map(int, sys.argv[1:])), indent=2, allow_nan=False))
