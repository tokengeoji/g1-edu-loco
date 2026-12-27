"""Isolate one reference loss in a CPU copy of the trained Actor and Adam state."""
from pathlib import Path
import copy
import json
import sys
import tarfile

import numpy as np
import torch
from torch import nn
from actor_drift import read_panel, responses, PUBLIC, rms, sha
from target_exposure import load_policy, probability


def panel(n, path, released, train):
    x, _, _, labels = read_panel(n)
    with tarfile.open(f'audit/shadow_{n}/observations.tar') as f:
        headers = sorted(f.extractfile('observations/hashes.txt').read().decode().splitlines())
    ids = np.repeat([int(s.split('_')[3]) for s in headers], [int(s.split()[2]) for s in headers])
    assert set(ids)==set(range(1,101))
    keep = (np.char.endswith(labels, '_walk') & ((ids<=80) if train else (ids>80)))
    x = x[keep]
    return (torch.from_numpy(x), torch.from_numpy(responses(x,released)), responses(x,path),
            labels[keep], ids[keep])


def project_reference(y, idx, q, scale, sign, lo, hi):
    # Only the frozen teacher target changes. Keep all already feasible entries exact.
    assert sorted(idx.tolist())==list(range(29))
    assert np.all(abs(sign)==1) and np.all(scale>0) and np.all(lo<hi)
    chosen=y.detach().numpy()[:,idx]
    target=q+scale*sign*chosen
    clipped=np.clip(target,lo,hi)
    values=np.where(target==clipped,chosen,(clipped-q)*sign/scale).astype(np.float32)
    np.testing.assert_allclose(q+scale*sign*values,clipped,rtol=0.,atol=3e-7)
    return torch.from_numpy(values[:,np.argsort(idx)].copy())


def probe(update):
    policy,std,hw,receipt = load_policy(update)
    released = Path('physx/lib/stair-model/exported/actor.onnx')
    assert sha(released.read_bytes())==PUBLIC
    pt = Path(f'boundary/gpu1_u{update}/after1/update-{update:06d}.pt')
    state = torch.load(pt, map_location='cpu', weights_only=True)
    groups = state['optimizer']['param_groups']
    group, = [g for g in groups if g['role']=='actor_encoder']
    params = dict(zip(state['mean_policy'],group['params']))
    assert len(params)==len(state['mean_policy'])==16
    actor = {k[6:]:v for k,v in state['mean_policy'].items() if k.startswith('actor.')}
    slots = {params['actor.'+k]:state['optimizer']['state'][params['actor.'+k]] for k in actor}
    steps, = {int(slot['step']) for slot in slots.values()}
    lr = group['lr']
    coef = state['metrics']['official_anchor_coef']
    assert lr==state['metrics']['next_learning_rate'] and coef==.005
    assert group['role']=='actor_encoder' and all(k.startswith('actor.') for k in list(params)[8:])
    idx = np.array(hw['actor_indices'])
    q,scale,sign,lo,hi = [np.array(hw[k]) for k in
        ('q_default_rad','action_scale_rad','actor_to_physx_sign','position_lower_rad','position_upper_rad')]
    legs = np.array([any(k in s for k in ('hip_','knee_','ankle_')) for s in hw['order_physx']])
    assert legs.sum()==12 and sorted(idx.tolist())==list(range(29))
    weights = scale[np.argsort(idx)]**2
    weights = torch.tensor(weights/weights.mean(), dtype=torch.float32)
    assert torch.allclose(weights[idx],torch.tensor(scale**2/np.mean(scale**2),dtype=weights.dtype))
    out = dict(update=update,receipt=receipt,lr=lr,coef=coef,step=steps,minibatch=512,steps=20,
               public=PUBLIC,folds=[])
    for source,test in [(1000,1050),(1050,1000)]:
        x,y,onnx_fit,labels,ids = panel(source,policy,released,True)
        a,b,z,names,held = panel(test,policy,released,False)
        assert set(ids).isdisjoint(held)
        projected=project_reference(y, idx, q, scale, sign, lo, hi)
        def restore():
            net=nn.Sequential(nn.Linear(896,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),
                              nn.Linear(256,128),nn.ELU(),nn.Linear(128,29))
            net.load_state_dict(actor)
            opt=torch.optim.Adam(net.parameters(),lr=lr)
            opt.load_state_dict(copy.deepcopy(dict(param_groups=[dict(group, params=list(slots))],state=slots)))
            for v,slot in zip(net.parameters(),slots.values()):
                assert v.shape==slot['exp_avg'].shape==slot['exp_avg_sq'].shape
                assert all(torch.equal(opt.state[v][k],s) for k,s in slot.items())
            return net,opt
        def infer(net,inputs):
            with torch.no_grad():
                return torch.cat([net(r) for r in inputs.split(512)]).numpy()
        init,_=restore()
        base=infer(init,a)
        train_base=infer(init,x)
        parity=max(float(abs(base-z).max()),float(abs(train_base-onnx_fit).max()))
        assert parity<2e-5,parity

        def measure(net):
            raw=infer(net,a)
            result={}
            public=b.numpy()
            for key in ('UP','DOWN'):
                m=names==key+'_walk'
                cand=raw[m][:,idx].astype(float)
                ref=public[m][:,idx].astype(float)
                mu=q+scale*sign*cand
                target=q+scale*sign*ref
                risk=probability(mu,std[idx]*scale,lo,hi)
                dist=np.maximum(0.,np.maximum(lo-mu,mu-hi))
                kl=.5*np.square((raw[m]-base[m])/std).sum(1)
                result[key]=dict(n=int(sum(m)),starts=len(set(held[m])),raw=rms(cand-ref),
                    leg_raw=rms((cand-ref)[:,legs]),leg_target_rad=rms(((cand-ref)*scale)[:,legs]),
                    clipped_leg_rad=rms((np.clip(mu,lo,hi)-np.clip(target,lo,hi))[:,legs]),
                    outside=float((1.-(1.-risk).prod(1)).mean()),
                    excess_rad=float(dist.sum(1).mean()),kl=float(kl.mean()))
            return result

        fold=dict(fit=source,test=test,rows=len(x),parity=parity,baseline=measure(init),cases=[],
                  clipped_fit_rows=int((projected!=y).any(1).sum()),teacher={})
        for key in ('UP','DOWN'):
            m=names==key+'_walk'
            target=q+scale*sign*b.numpy()[m][:,idx]
            excess=np.maximum(0.,np.maximum(lo-target,target-hi))
            fold['teacher'][key]=dict(any_outside=float((excess>0).any(1).mean()),
                                      mean_excess_rad=float(excess.sum(1).mean()))
        for seed in (123,456,789):
            rng=np.random.default_rng(seed)
            draws=[np.flatnonzero(labels==k+'_walk') for k in ('UP','DOWN')]
            order=[np.concatenate([rng.choice(r,256,replace=False) for r in draws]) for _ in range(20)]
            # Same rate for all losses. Use fit-set KL only to pick a common rate.
            # The permutations are held fixed, also across retries.
            attempts=[]
            limit=state['metrics']['target_kl']
            for halvings in range(6):
                rate=lr/(2**halvings)
                pair=[]
                for kind,w,teacher in [('raw',torch.ones_like(weights),y),
                                       ('physical',weights,y),('bounded',torch.ones_like(weights),projected)]:
                    net,opt=restore()
                    opt.param_groups[0]['lr']=rate
                    for part in order:
                        delta=(net(x[part])-teacher[part])/.05
                        loss=.5*coef*(delta.square()*w).mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                        opt.step()
                    assert all(int(v['step'])==steps+20 for v in opt.state.values())
                    kl=.5*np.square((infer(net,x)-train_base)/std).sum(1).mean()
                    pair.append(dict(seed=seed,loss=kind,lr=rate,fit_kl=float(kl),results=measure(net)))
                attempts.append(pair)
                if all(v['fit_kl']<=limit for v in pair):
                    break
            else:
                raise ValueError('no comparable trial within training KL')
            fold.setdefault('rejected',[]).extend(item for pair in attempts[:-1] for item in pair)
            fold['cases'].extend(attempts[-1])
            out['target_kl']=limit
        out['folds'].append(fold)
    assert all(int(s['step'])==steps for s in slots.values())
    assert receipt['checkpoint']==sha(pt.read_bytes())
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    print(json.dumps(probe(int(sys.argv[1])),indent=2,allow_nan=False))
