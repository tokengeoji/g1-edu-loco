"""Separate policy and entropy gradients from consecutive saved Adam moments.

Input is the output of scale_extract.py. Checks refer to the active v3 optimizer,
its separately clipped log_std group and Independent(Normal(...), 1) entropy.
Estimates hold the recorded policy, observations and actions fixed.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ENTROPY = .006
TOL = 1.e-6


def decompose(m, v, steps):
    """Return normalized beta1-weighted gradients, with a conservative clipping test."""
    if not (m.shape == v.shape == (len(steps)+1, 29) and (steps == 20).all()
            and np.isfinite(m).all() and np.isfinite(v).all() and (v >= 0).all()):
        raise ValueError('Adam input')
    b = (.999 ** steps)[:, None]
    dv = v[1:] - b*v[:-1]
    # A unit clipped gradient would add at least .001 * .999**(steps-1)
    # to the sum of the second moments. Require a wide margin for FP32.
    bound = dv.sum(axis=1) / (.001 * .999**(steps-1))
    if dv.min() < -1.e-8 or not ((bound >= 0) & (bound < .5)).all():
        raise ValueError('cannot rule out clipping or inconsistent moments')
    b = (.9 ** steps)[:, None]
    full = (m[1:] - b*m[:-1])/(1.-b)
    # d[-c H(Normal(mu, exp(log_std)))] / d log_std = -c per axis.
    return full, full + ENTROPY, bound


def counts(x):
    return dict(negative=int((x < -TOL).sum()), near_zero=int((abs(x) <= TOL).sum()),
                positive=int((x > TOL).sum()))


def summarize(base, gpu, end, path):
    folder = base / f'gpu{gpu}_u{end}' / f'after{gpu}'
    first = end-50
    start_folder = base / f'gpu{gpu}_u{first}' / f'after{gpu}'
    hw = json.loads((folder/'hardware.json').read_text())
    idx = np.array(hw['actor_indices'])
    if sorted(idx.tolist()) != list(range(29)) or len(set(hw['order_physx'])) != 29:
        raise ValueError('joint order')
    raw = path.read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    if [r['update'] for r in rows] != list(range(first, end+1)):
        raise ValueError('incomplete window')
    x, m, v = [np.array([r[k] for r in rows], float)[:, idx] for k in ('scale','m','v')]
    sigma = np.exp(x)
    steps = np.diff([r['step'] for r in rows])
    for i, row in enumerate(rows):
        meta = json.loads(((folder if i else start_folder) /
                           f"update-{row['update']:06d}.json").read_text())
        if (row['sha256'] != meta['checkpoint_sha256'] or row['update'] != meta['update']
                or meta['optimizer_schedule'] != 'official-split-adaptive-v3'):
            raise ValueError('checkpoint metadata')
        np.testing.assert_allclose(sigma[i].mean(), meta['mean_std_after'], rtol=0, atol=1.e-7)
        if i:
            if steps[i-1] != meta['optimizer_steps']:
                raise ValueError('Adam step')
            np.testing.assert_allclose(sigma[i-1].mean(), meta['mean_std_before'], rtol=0, atol=1.e-7)
            np.testing.assert_allclose(abs(x[i]-x[i-1]).max(), meta['max_log_std_change'],
                                       rtol=0, atol=1.e-7)
    full, policy, bound = decompose(m, v, steps)
    terms = {}
    for name, g in [('observed', full), ('half_entropy', policy-.003), ('policy_only', policy)]:
        terms[name] = dict(mean=float(g.mean()), per_update=counts(g.mean(1)),
                           per_axis=counts(g.mean(0)), update_axis=counts(g))
    return dict(gpu=gpu, first=first+1, last=end, steps=int(steps.sum()),
                input_sha256=hashlib.sha256(raw).hexdigest(), max_norm_squared_bound=float(bound.max()),
                std_before=float(sigma[0].mean()), std_after=float(sigma[-1].mean()),
                std_increased=int((np.diff(sigma.mean(1)) > 0).sum()), sign_tolerance=TOL,
                gradient=terms, axes={k:dict(std_before=sigma[0,j], std_after=sigma[-1,j],
                full=full[:,j].mean(), policy=policy[:,j].mean())
                for j,k in enumerate(hw['order_physx'])})


if __name__ == '__main__':
    gpu, end = map(int, sys.argv[1:3])
    report = summarize(Path('boundary'), gpu, end, Path(sys.argv[3]))
    print(json.dumps(report, indent=2, allow_nan=False))
