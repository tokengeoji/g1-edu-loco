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


def rate_bounds(w, initial_max):
    """Mean displacement in raw Actor units. Sum KL over axes and average over the sealed rollout."""
    if not math.isfinite(initial_max) or initial_max<=0:
        raise ValueError('invalid reference scale')
    lower,upper = [],[]
    count = 0
    for r in w:
        lo,hi = r['min_action_std'],r['max_action_std']
        mean,scale,kl = r['mean_shift_kl'],r['scale_only_kl'],r['post_update_exact_kl']
        if not (0<lo<=hi and 0<=mean and 0<=scale and 0<=kl<=r['target_kl']
                and abs(mean+scale-kl)<1.e-7):
            raise ValueError('inconsistent decomposition')
        # The reported extrema are float32 approximations. Allow an outward rounding margin.
        unit = math.sqrt(2*mean/29)
        lower.append(lo*(1.-1.e-6)*unit)
        upper.append(hi*(1.+1.e-6)*unit)
        count += .5*29*(lower[-1]/(initial_max*(1.+1.e-6)))**2 > r['target_kl']
    total = math.fsum(r['mean_shift_kl']+r['scale_only_kl'] for r in w)
    return dict(first=w[0]['update'],last=w[-1]['update'],
                lower=fmean(lower),upper=fmean(upper),exceeds_initial_min_count=count,
                scale_fraction=math.fsum(r['scale_only_kl'] for r in w)/total if total else None,
                mean_kl=fmean(r['post_update_exact_kl'] for r in w),
                mean_std=fmean(r['mean_std_after'] for r in w),
                mean_lr=fmean(r['learning_rate'] for r in w))


def history(gpu, last, rates=False):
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
    if rates:
        initial = rows[1]
        if not initial['critic_only'] or initial['max_log_std_change']!=0:
            raise ValueError('missing initial scale')
        maximum = initial['max_action_std']
        return dict(gpu=gpu,initial_max=maximum,windows=[
            rate_bounds([rows[k] for k in range(u-49,u+1)],maximum) for u in range(50,last+1,50)])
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
    rates = sys.argv[-1]=='--rates'
    print(json.dumps(history(*map(int,sys.argv[1:-1] if rates else sys.argv[1:]),rates=rates),
                     indent=2,allow_nan=False))
