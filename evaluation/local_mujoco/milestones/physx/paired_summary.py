"""Measure agreement on the same starts, candidates and update in two simulators."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def objective(scores):
    return scores[:, ::2].mean(1) + .22*scores[:, ::2].min(1) + .20*scores[:, 1::2].mean(1)


def ranks(x):
    # Use midranks, including ties. Inputs contain seven trial candidates.
    return np.array([(x < y).sum() + .5*((x == y).sum()-1) for y in x])


def concordance(x, y):
    a, b = ranks(x), ranks(y)
    return None if a.std()*b.std() == 0 else float(np.corrcoef(a,b)[0,1])


def aggregate(first, last):
    assert last >= first > 0
    flags, scores, leaders, summary = [], [], [], []
    for u in range(first, last+1):
        d = Path('paired/output')/f'u{u:06d}'
        ck = Path('physx/search/records')/f'update-{u:06d}.json'
        proof = Path('physx/search/verified')/ck.name
        pv, mv = read(proof), read(d/'verified.json')
        px, mj = read(ck), read(d/'result.json')
        req = read(d/'request.json')
        assert sha(ck) == pv['sha256'] and px['update'] == pv['update'] == u
        assert mv['verified'] and mv['result'] == sha(d/'result.json') and mv['update'] == u
        assert sha(d/'request.json') == mj['request']
        assert all(req[k] == px[k] for k in ('update','pop','starts'))
        fp, fm = np.array(px['safe']), np.array(mj['safe'])
        sp, sm = np.array(px['scores']), np.array(mj['score'])
        assert fp.shape == fm.shape == sp.shape == sm.shape == (7,4)
        assert np.isfinite(sp).all() and np.isfinite(sm).all()
        flags.append([fp, fm])
        scores.append([sp, sm])
        op, om, ob = (objective(x) for x in (sp, sm, np.minimum(sp, sm)))
        selected = ob if 'paired' in px else op
        if u>150:
            depth = np.array(px['selection_first_depth'])
            assert depth.shape==sp.shape and np.isfinite(depth).all()
            corrected = np.where((depth>=.531).all(0), sp.mean(0), sp)
            selected = objective(np.minimum(corrected,sm))
        np.testing.assert_allclose(px['objectives'], selected, atol=1.e-10, rtol=0)
        top = [np.argsort(-x,kind='stable')[:3] for x in (op, om, ob)]
        leaders.append(dict(overlap=len(set(top[0]) & set(top[1])),
                            same=bool(top[0][0] == top[1][0]), rank_r=concordance(op, om)))
        summary.append([pv['ticks'], mv['physics_ticks'], max(mv['max_action_error'],pv['max_error'])])
    f = np.array(flags)
    s = np.array(scores)
    ticks = np.array(summary)
    corr = [a['rank_r'] for a in leaders if a['rank_r'] is not None]
    out = dict(first=first, last=last, updates=len(f), paired_episodes=int(f[:,0].size),
               ticks_physx=int(ticks[:,0].sum()), ticks_mujoco=int(ticks[:,1].sum()),
               max_error=float(ticks[:,2].max()), overlap_total=sum(a['overlap'] for a in leaders),
               same_winner=sum(a['same'] for a in leaders), ranked_updates=len(corr),
               mean_spearman=float(np.mean(corr)) if corr else None)
    for direction, k in [('UP',0),('DOWN',1)]:
        a, b = f[:,0,:,k::2], f[:,1,:,k::2]
        both = a & b
        mask = (a.astype(int)+2*b).ravel()
        # A block contains seven candidates on one shared start.
        x, y = (s[:,i,:,k::2].transpose(0,2,1).reshape(-1,7) for i in range(2))
        rho = [v for p,q in zip(x,y) if (v:=concordance(p,q)) is not None]
        out[direction] = dict(total=int(mask.size), neither=int((mask==0).sum()),
                              physx_only=int((mask==1).sum()), mujoco_only=int((mask==2).sum()),
                              both=int(both.sum()), physx=int(a.sum()), mujoco=int(b.sum()),
                              any_common_candidate=int(both.any(1).sum()), starts=len(x),
                              ranked_starts=len(rho), mean_spearman=float(np.mean(rho)) if rho else None)
    return out


if __name__ == '__main__':
    print(json.dumps(aggregate(int(sys.argv[1]), int(sys.argv[2])), indent=2, allow_nan=False))
