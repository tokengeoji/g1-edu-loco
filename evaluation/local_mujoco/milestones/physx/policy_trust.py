"""Single scalar weight interpolation as an offline policy-drift test."""
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from feedback_drift import inputs, read, sha, ex, export_residual

BUDGET=.003


def scale_to_budget(measure,limit=BUDGET,steps=12):
    lo,hi=0.,1.
    if measure(1.)<=limit:
        return 1.
    for _ in range(steps):
        t=(lo+hi)/2
        if measure(t)<=limit:
            lo=t
        else:
            hi=t
    # This only selects an observed feasible point. No claim about the
    # behavior of a nonlinear network on untested intervals.
    return lo


def weights(origin,end,alpha):
    assert 0.<=alpha<=1. and set(origin)==set(end)
    return {k:torch.lerp(v,end[k],alpha) for k,v in origin.items()}


def score(mean,std,old,old_std,action,adv):
    def log_prob(mu,sigma):
        return (-.5*((action-mu)/sigma).square()-sigma.log()).sum(1)
    ratio=(log_prob(mean,std)-log_prob(old,old_std)).exp()
    clipped=torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2))
    kl=((std/old_std).log()+.5*((old_std/std).square()+((old-mean)/std).square()-1.)).sum(1)
    assert torch.isfinite(kl).all() and torch.isfinite(ratio).all() and kl.min()>-1.e-8
    return dict(kl=kl,objective_delta=clipped-adv,clipped=(abs(ratio-1)>.2).double())


def advantages(source,hashes):
    data=[]
    for name,digest in hashes.items():
        with np.load(source/name.replace('.npz','_adv.npz'))as r:
            assert digest==str(r['source']) and r['valid'].all()
            x=torch.from_numpy(r['advantage'])
            assert x.shape==(5880,)
            variables=(x-x.mean())/(x.std(unbiased=False)+1.e-8)
            idx=np.arange(5880)
            np.testing.assert_array_equal(idx[(idx//14)%5==idx%14%5],r['index'])
            data.append(variables[r['index']].double())
    return torch.cat(data)


@torch.no_grad()
def perform(ns,source=Path('audit/f200b_reference')):
    torch.set_num_threads(2)
    names,x=inputs(source)
    adv=advantages(source,names)
    path=Path('pilots/gpu1_physxfit_200')
    base=Path(os.environ['G1_EARLY_UPDATE'])
    feedback,_,recipe,_=export_residual.prepare(path)
    assert sha(base)==recipe['base']
    hw=read(path/'after1/hardware.json')
    order=np.argsort(hw['actor_indices'])
    nominal=(torch.tensor(hw['q_default_rad'])*torch.tensor(hw['actor_to_physx_sign']))[order]
    body,depth,mem=x['body'],x['depth'],x['feedback_memory']
    assert body.shape==(4704,768)
    q=nominal.double()+body[:,275:304].double()
    context=torch.stack((depth[:,-1].mean((1,2)),mem[:,0],body[:,69],mem[:,1].double()*.02),1)
    start=ex._load_checkpoint(base)
    network=ex.StairMeanPolicy().eval()
    ref=start['mean_policy']
    deviation=start['log_std'].exp().double()
    network.load_state_dict(ref)
    def evaluate(sub):
        raw=torch.cat([network(b,z) for b,z in zip(body[sub].split(256),depth[sub].split(256),strict=True)])
        return feedback(raw,q[sub],context[sub])
    initial=evaluate(slice(None))
    old=torch.distributions.Independent(torch.distributions.Normal(initial,deviation.float()),1)
    max_error=float((old.log_prob(x['raw_action'])-x['old_log_prob']).abs().max())
    assert max_error<.0003
    initial=initial.double()
    calibration=torch.arange(4704)<2352
    active=body[:,69]>0
    up=x['slot']%2==0
    groups={'up':active&up,'down':active&~up,'stand':~active}
    def summarize(mean,std):
        values=score(mean,std,initial,deviation,x['raw_action'].double(),adv)
        scaled=(mean-initial)*feedback.scale*1000
        result={}
        for seed,select in [('fit',calibration),('held',~calibration)]:
            samples=result[seed]={}
            for cat,mask in groups.items():
                use=mask&select
                samples[cat]=dict(n=int(use.sum()),rms_mrad=float(scaled[use].square().mean().sqrt()),
                           **{key:float(val[use].mean())for key,val in values.items()})
                samples[cat]['window_delta']=[float(values['objective_delta'][use&(torch.arange(4704)//1176%2==w)].mean())
                                                    for w in range(2)]
        return result
    results=dict(sources=names,base=recipe['base'],budget=BUDGET,old_logp_error=max_error,
                 design_sha256=sha(Path('audit/f200b_trust.plan')),values={})
    for n in ns:
        d=Path(f'pilots/gpu1_f200b_{n}')
        ck=d/f'after1/update-{n+346:06}.pt'
        assert read(ck.with_suffix('.json'))['checkpoint_sha256']==sha(ck)
        data=ex._load_checkpoint(ck)
        assert data['metrics']['target_kl']==BUDGET
        target=data['mean_policy']
        network.load_state_dict(target)
        new=evaluate(slice(None)).double()
        full=summarize(new,data['log_std'].exp().double())
        def measure(alpha):
            network.load_state_dict(weights(ref,target,alpha))
            mean=evaluate(slice(0,2352)).double()
            kl=.5*((initial[:2352]-mean)/deviation).square().sum(1)
            return max(float(kl[mask[:2352]].mean())for mask in groups.values())
        frac=scale_to_budget(measure)
        network.load_state_dict(weights(ref,target,frac))
        mean=evaluate(slice(None)).double()
        tested=summarize(mean,deviation)
        assert max(v['kl'] for v in tested['fit'].values())<=BUDGET+1.e-6
        held=tested['held']
        ok=(all(held[s]['objective_delta']>=0 for s in ('up','down')) and
            max(v['kl'] for v in held.values())<=BUDGET)
        print(n,frac,ok,[(s,round(v['kl'],6),round(v['objective_delta'],6))for s,v in held.items()],flush=True)
        results['values'][n]=dict(checkpoint=sha(ck),fraction=frac,full=full,projected=tested,
                                  fixed_width=summarize(new,deviation),meets_gate=ok)
    return results


if __name__=='__main__':
    indices=[int(n) for n in sys.argv[1:]]
    out=perform(indices)
    dest=Path(f'reports/gpu1_f200b_{indices[-1]}_trust.json')
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
