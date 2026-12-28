"""Compare PPO objectives on disjoint matched batches without accessing an active trainer."""
from pathlib import Path
from copy import deepcopy
import json
import os
import sys

import numpy as np
import torch
from torch.distributions import kl_divergence
from ppo_batch import save, sha, source_hash


def standard(a):
    return (a-a.mean())/(a.std(unbiased=False)+1.e-8)


def normalize(a, masks, split):
    if not split:
        return standard(a)
    result = torch.empty_like(a)
    assert torch.stack(list(masks.values())).sum(0).eq(1).all()
    for subset in masks.values():
        result[subset] = standard(a[subset])
    return result


def load_window(path,i,m):
    idx = json.loads((path/'sample.json').read_text())
    assert idx['checkpoint']==m['checkpoint_sha256'] and idx['source']==m['source_sha256']
    info = idx['windows'][i]
    for name in ['batch','ticks']:
        assert sha(path/f'{name}{i}.npz')==info[name]
    with np.load(path/f'batch{i}.npz') as data:
        z = {k:torch.from_numpy(data[k]).cuda() for k in data.files}
    if 'depth_index' in z:
        z['depth_history'] = z.pop('depth_frames')[z.pop('depth_index').long()]
    w = z['decision_width'] = idx['lanes']
    z['body_history'] = z['critic_input'][:,:768]
    n = len(z['reward'])
    assert w==14 and n==420*w and z['valid'].all()
    assert torch.equal(z['slot'],torch.arange(w,device='cuda').repeat(420))
    assert torch.equal(z['terminal'],z['reason']!=0)
    assert (z['next_value'][z['terminal']]==0).all()
    cont = ~z['terminal'][:-w]
    torch.testing.assert_close(z['next_value'][:-w][cont],z['value'][w:][cont],rtol=0,atol=0)
    c = torch.zeros(w,dtype=torch.float64,device='cuda')
    a = z['advantage'].reshape(-1,w)
    td = (z['reward'].double()+z['next_value'].double()-z['value'].double()).view(-1,w)
    for t in range(419,-1,-1):
        c = td[t]+.95*c*(~z['terminal'].view(-1,w)[t])
        torch.testing.assert_close(c,a[t].double(),atol=2.e-5,rtol=1.e-6)
    torch.testing.assert_close(a.flatten()+z['value'],z['returns'],atol=0,rtol=0)
    masks = {d:torch.tensor([s==d for s in idx['directions']],device='cuda').repeat(420)
             for d in ('up','down')}
    return z,masks,idx


def gradients(actor,critic,scale,z,masks,split):
    from simulation.isaaclab.stair_train import distribution
    advantage = normalize(z['advantage'],masks,split)
    grads,detail = {},{}
    for name,mask in masks.items():
        ids = torch.where(mask)[0]
        policy = distribution(actor,scale,z,ids)
        ratio = torch.exp(policy.log_prob(z['raw_action'][ids])-z['old_log_prob'][ids])
        assert (ratio-1).abs().max()<.002
        # At the behavior policy the ratio is inside the clipping interval.
        surrogate = -(ratio*advantage[ids]).mean()
        predicted = critic(z['critic_input'][ids]).reshape(-1)
        value_loss = .5*(predicted-z['returns'][ids]).square().mean()
        groups = dict(actor=list(actor.actor.parameters()),encoder=list(actor.encoder.parameters()),
                      scale=[scale],critic=list(critic.parameters()))
        actor.zero_grad(set_to_none=True)
        critic.zero_grad(set_to_none=True)
        scale.grad = None
        (surrogate+value_loss).backward()
        grads[name] = {k:torch.cat([p.grad.detach().flatten() for p in ps]) for k,ps in groups.items()}
        a = z['advantage'][ids]
        detail[name] = dict(n=len(ids),adv_mean=float(a.mean()),adv_std=float(a.std(unbiased=False)),
                            standardized_rms=float(advantage[ids].square().mean().sqrt()),
                            norm={k:float(v.norm()) for k,v in grads[name].items()})
    detail['cosine'] = {k:float(torch.nn.functional.cosine_similarity(
        grads['up'][k],grads['down'][k],dim=0)) for k in grads['up']}
    return detail


@torch.no_grad()
def score(actor,critic,scale,old,old_scale,ref,z,masks):
    from simulation.isaaclab.stair_train import distribution, CLIP
    advantage = standard(z['advantage'])
    result = {}
    for name,mask in masks.items():
        ids = torch.where(mask)[0]
        a,b = [distribution(net,s,z,ids) for net,s in ((old,old_scale),(actor,scale))]
        ref_mean = ref(z['body_history'][ids],z['depth_history'][ids])
        delta = b.log_prob(z['raw_action'][ids])-a.log_prob(z['raw_action'][ids])
        ratio = torch.exp(delta)
        gain = torch.minimum(ratio*advantage[ids],
                             ratio.clamp(1.-CLIP,1.+CLIP)*advantage[ids])-advantage[ids]
        pred = critic(z['critic_input'][ids]).view(-1)
        result[name] = dict(kl=float(kl_divergence(a,b).mean()), gain=float(gain.mean()),
                            clipped=float(((ratio-1.).abs()>CLIP).float().mean()),
                            old_rmse=float((a.mean-ref_mean).square().mean().sqrt()),
                            new_rmse=float((b.mean-ref_mean).square().mean().sqrt()),
                            critic_rmse=float((pred-z['returns'][ids]).square().mean().sqrt()))
    return result


def compare(m,train,held,i):
    from simulation.isaaclab import stair_hiking as h
    z,masks,idx = load_window(train,i,m)
    test,tm,tidx = load_window(held,i,m)
    assert idx['seed']!=tidx['seed'] and idx.get('material_offset',0)!=tidx.get('material_offset',0)
    orig = torch.load('input.pt',weights_only=True,map_location='cpu')
    output = dict(index=i,train=idx['seed'],held=tidx['seed'],modes={})
    for split in (False,True):
        actor = h.StairMeanPolicy(h.MODEL).cuda()
        critic,scale,opt,ref,_ = h.state_from_release(actor,m,deepcopy(orig))
        old,old_scale = deepcopy(actor).eval(),scale.detach().clone()
        diag = gradients(actor,critic,scale,z,masks,split)
        opt.zero_grad(set_to_none=True)
        batch = dict(z,advantage=normalize(z['advantage'],masks,True)) if split else z
        torch.manual_seed(idx['seed']*10+i)
        stats = h.ppo_update(actor,critic,scale,opt,batch,official_reference=ref,anchor_coef=h.ANCHOR_COEF)
        assert stats['optimizer_steps']==20 and stats['post_update_exact_kl']<=m['target_kl']
        arm = dict(gradient=diag,train=score(actor,critic,scale,old,old_scale,ref,z,masks),
                   held=score(actor,critic,scale,old,old_scale,ref,test,tm),
                   critic_hash=h.actor_digest(critic.state_dict()),actor_hash=h.actor_digest(actor.state_dict()),
                   stats={k:stats[k] for k in ('learning_rate','critic_lr','optimizer_steps','post_update_exact_kl',
                          'pre_update_log_prob_max_abs_error','ratio_clip_fraction','mean_action_std',
                          'value_loss','policy_loss','entropy','anchor_raw_action_rmse_after')},
                   retries=len(stats['rejected_ppo_candidates']))
        name = 'by_direction' if split else 'pooled'
        output['modes'][name] = arm
        print(idx['seed'],i,name,arm['gradient']['cosine']['actor'],arm['stats']['post_update_exact_kl'],
              *(arm['held'][d]['gain'] for d in ('up','down')),flush=True)
    return output


def main():
    torch.set_num_threads(1)
    m = json.loads(Path('input.json').read_text())
    assert sha(Path('input.pt'))==m['checkpoint_sha256']
    assert source_hash(Path('physx/code'))[1]==m['source_sha256']
    assert set(m['courses']['env'])=={'G1_STAIR_'+k for k in ('DOMAIN_PROFILE','LANE_LAYOUT','OBS_NOISE',
                                                             'CRITIC_CONTEXT','TARGET_LIMIT')}
    os.environ.update(m['courses']['env'])
    a,b = (Path('physx')/name for name in sys.argv[1:])
    results = [compare(m,p,q,i) for p,q in ((a,b),(b,a)) for i in range(2)]
    save(Path('output/sample.json'),dict(parent=m['update'],checkpoint=m['checkpoint_sha256'],
                                        source=m['source_sha256'],comparisons=results))


if __name__=='__main__':
    main()
