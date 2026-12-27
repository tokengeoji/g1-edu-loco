"""Expected position saturation at fixed Actor inputs, before any controller clamp.

No physics or robot actions are executed. Each row is conditional on one previously
archived observation and depth latent, not a new episode.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr
import torch

from actor_drift import read, sha, responses, read_panel


def load_policy(n):
    model = f'gpu1_u{n}'
    folder = Path('boundary')/model
    receipt = read(folder/'checkpoint.json')
    info = read(folder/model/'export.json')
    path = folder/model/'exported/actor.onnx'
    pt = folder/f'after1/update-{n:06}.pt'
    assert n == receipt['update'] == info['update']
    assert sha(pt.read_bytes()) == info['sha256'] == receipt['sha256']
    assert sha(path.read_bytes()) == info['files'][path.name]
    state = torch.load(pt, map_location='cpu', weights_only=True)
    scale = state['log_std'].exp().detach()
    assert scale.shape == (29,) and abs(scale.mean().item()-receipt['std']) < 1.e-7
    assert torch.isfinite(scale).all() and (scale>0).all()
    hw = folder/'after1/hardware.json'
    return path, scale.double().numpy(), read(hw), dict(
        checkpoint=info['sha256'], actor=info['files'][path.name], hardware=sha(hw.read_bytes()))


def probability(mean, spread, lower, upper):
    # The two tail events are disjoint. Evaluate the upper tail by symmetry.
    assert np.isfinite(mean).all() and np.isfinite(spread).all() and (spread>0).all()
    assert (upper>lower).all()
    p = ndtr((lower-mean)/spread) + ndtr((mean-upper)/spread)
    assert ((p>=0)&(p<=1)).all()
    return p


def stats(prob, base, mask):
    p = prob[mask]
    # Independent action noise at the current decision only.
    return dict(decisions=len(p), any_pct=float(100*(1.-np.prod(1.-p,axis=1)).mean()),
        expected_axes=float(p.sum(1).mean()), per_axis_pct=(100*p.mean(0)).tolist(),
        deterministic_any_pct=float(100*base[mask].any(1).mean()),
        deterministic_axis_pct=(100*base[mask].mean(0)).tolist())


def report(updates):
    assert updates==sorted(set(updates)) and {1000,1050}.issubset(updates)
    actors = {n:load_policy(n) for n in updates}
    hw = actors[1000][2]
    assert all(a[2]==hw for a in actors.values())
    idx = np.array(hw['actor_indices'])
    signs = np.array(hw['actor_to_physx_sign'])
    q0, scale, lo, hi = [np.array(hw[f]) for f in
        ('q_default_rad','action_scale_rad','position_lower_rad','position_upper_rad')]
    assert sorted(idx.tolist())==list(range(29)) and (abs(signs)==1).all() and (scale>0).all()
    assert (lo<q0).all() and (q0<hi).all()
    std = {n:a[1][idx]*scale for n,a in actors.items()}
    result = dict(axes=hw['order_physx'],models={n:dict(**a[3],std_rad=std[n].tolist())
                  for n,a in actors.items()},panels={})
    for ref in (1000,1050):
        x, old, mid, label = read_panel(ref)
        data = dict(archive=sha(Path(f'audit/shadow_{ref}/observations.tar').read_bytes()),
                    decisions=len(x), by_mean={})
        prior = read(Path(f'boundary/gpu1_u{ref}/summary.json'))
        for n, (path,_,_,_) in actors.items():
            y = responses(x,path)
            if n in (1000,1050):
                np.testing.assert_array_equal(y, old if n==1000 else mid)
            mu = q0 + scale*y[:,idx]*signs
            # Cross-check the joint order and signs using an inverse permutation.
            inv = np.argsort(idx)
            np.testing.assert_allclose(((mu-q0)/scale*signs)[:,inv], y, rtol=0., atol=1.e-12)
            outside = (mu<lo)|(mu>hi)
            if n==ref:
                data['replayed_counts'] = {}
                for di in ('UP','DOWN'):
                    on = outside[label==di+'_walk'].sum(0)
                    start = outside[label==di+'_start'].sum(0)
                    targets = prior[di]['axis']['raw_target']
                    np.testing.assert_array_equal(on+start, [targets.get(k,[0,0])[1] for k in hw['order_physx']])
                    data['replayed_counts'][di] = dict(start=start.tolist(), walking=on.tolist())
            data['by_mean'][n] = {}
            for sigma,spread in std.items():
                p = probability(mu,spread,lo,hi)
                data['by_mean'][n][sigma] = {
                    di:stats(p,outside,label==di+'_walk') for di in ('UP','DOWN')}
        result['panels'][ref] = data
    return result


if __name__=='__main__':
    print(json.dumps(report(list(map(int,sys.argv[1:]))),indent=2,allow_nan=False))
