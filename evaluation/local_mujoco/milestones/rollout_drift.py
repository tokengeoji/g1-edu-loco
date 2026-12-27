"""Decompose reference error on the same rollout and on consecutive rollouts."""
import json
from pathlib import Path
from statistics import fmean, median
import sys
import math


def drift(w):
    if len(w) != 50 or any(r['update'] != w[0]['update']+i for i,r in enumerate(w)):
        raise ValueError('expected 50 consecutive updates')
    a = [r['anchor_raw_action_rmse_before'] for r in w]
    b = [r['anchor_raw_action_rmse_after'] for r in w]
    action = [q-p for p,q in zip(a,b)]
    replacement = [p-q for p,q in zip(a[1:], b)]
    residual = b[-1]-a[0]-math.fsum(action)-math.fsum(replacement)
    if abs(residual)>1e-12 or len({r['anchor_hash'] for r in w})!=1:
        raise ValueError('reference or identity')
    bounds=[]
    for r,delta in zip(w,action):
        # Reverse triangle inequality for raw actions. mean_shift_kl sums over 29 axes.
        hi = r['max_action_std']*math.sqrt(2*r['mean_shift_kl']/29.)
        if abs(delta) > hi+1e-6:
            raise ValueError((r['update'], 'inconsistent RMSE and KL'))
        bounds.append(hi)
    return dict(first=w[0]['update'],last=w[-1]['update'],before=a[0],after=b[-1],
                mean_after=fmean(b),total=b[-1]-a[0],same_inputs=math.fsum(action),
                between_rollouts=math.fsum(replacement),median_same=median(action),
                farther=sum(z>1e-6 for z in action),closer=sum(z< -1e-6 for z in action),
                within_tolerance=sum(abs(z)<=1e-6 for z in action),
                mean_action_rms_bound=fmean(bounds),mean_scale=fmean(r['mean_std_after'] for r in w),
                mean_kl=fmean(r['post_update_exact_kl'] for r in w),
                mean_ref_kl=fmean(r['anchor_kl'] for r in w),
                ref_coef=sorted(set(r['official_anchor_coef'] for r in w)))


def history(gpu, last):
    rows={}
    for folder in ('boundary', 'prior/checkpoints'):
        for p in Path(folder).glob(f'gpu{gpu}_u*/after{gpu}/update-*.json'):
            n=int(p.stem.split('-')[-1])
            if n>last:
                continue
            r=json.loads(p.read_text())
            if r['update']!=n or rows.setdefault(n,r)!=r:
                raise ValueError(p.name)
    anchors={r['anchor_hash'] for r in rows.values()}
    if last%50 or len(anchors)!=1 or sorted(rows)!=list(range(1,last+1)):
        raise ValueError('reference or coverage')
    blocks=[drift([rows[k] for k in range(u-49,u+1)]) for u in range(50,last+1,50)]
    same=math.fsum(b['same_inputs'] for b in blocks)
    between=math.fsum(rows[n+1]['anchor_raw_action_rmse_before']-rows[n]['anchor_raw_action_rmse_after']
                      for n in range(1,last))
    change=blocks[-1]['after']-blocks[0]['before']
    if abs(same+between-change)>1e-12:
        raise ValueError('rollout joins')
    return dict(gpu=gpu,anchor_hash=anchors.pop(),same_inputs=same,between_rollouts=between,
                total=change,windows=blocks)


if __name__ == '__main__':
    print(json.dumps(history(*map(int,sys.argv[1:])),indent=2,allow_nan=False))
