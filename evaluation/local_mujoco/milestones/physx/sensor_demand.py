"""Instantaneous PD demand from the observations used by each mean policy."""
from pathlib import Path
import json
import os
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from feedback_drift import inputs, read, ex, export_residual, sha


def controller(hw):
    inv=np.argsort(hw['actor_indices'])
    def a(k):
        return torch.tensor(hw[k],dtype=torch.float64)[inv]
    sign=a('actor_to_physx_sign')
    default=a('q_default_rad')*sign
    lower,upper=a('position_lower_rad')*sign,a('position_upper_rad')*sign
    return dict(names=[hw['order_physx'][i] for i in inv],nominal=default,sign=sign,
                lo=torch.minimum(lower,upper),hi=torch.maximum(lower,upper),
                kp=a('kp_nm_per_rad'),kd=a('kd_nm_per_rad_s'),
                scale=a('action_scale_rad'),cap=a('max_motor_torque_nm'))


def envelope(hw,q,dq,mu,delta,dq_delta=0.):
    """All joints in canonical action order. Infeasible intervals are never treated as safe."""
    k,d=hw['kp'],hw['kd']
    q0=hw['nominal']
    target=torch.clamp(q0+mu*hw['scale'],hw['lo'],hw['hi'])
    demand=k*(target-q)-d*dq
    center=q+d/k*dq
    radius=(hw['cap']-d*dq_delta)/k-delta
    low=torch.maximum(hw['lo'],center-radius)
    high=torch.minimum(hw['hi'],center+radius)
    bad=low>high
    limited=torch.where(bad,target,torch.clamp(target,low,high))
    remainder=k*(limited-q)-d*dq
    assert torch.all((abs(remainder)+k*delta+d*dq_delta<=hw['cap']+1.e-8)|bad)
    return demand,limited-target,bad


def summarize(hw,q,dq,mu,mask,delta,dq_delta=0.):
    vals={}
    raw,shift,bad=envelope(hw,q[mask],dq[mask],mu[mask],delta,dq_delta)
    bounds=hw['cap']
    def pack(over):
        return dict(rows=int(over.any(1).sum()),axes={name:int(x) for name,x in
                    zip(hw['names'],over.sum(0)) if x})
    nominal=abs(raw)>bounds
    error=delta*hw['kp']+dq_delta*hw['kd']
    certain=abs(raw)-error>bounds
    possible=abs(raw)+error>bounds
    assert torch.all(~certain|nominal) and torch.all(~nominal|possible)
    for category,flags in [('estimate',nominal),('certain',certain),('possible',possible),('infeasible',bad)]:
        vals[category]=pack(flags)
    return dict(n=int(mask.sum()),**vals,max_shift_rad=float(abs(shift).max()),
        peak_ratio=float((abs(raw)/bounds).max()),
        peak_by_joint=dict(zip(hw['names'],(abs(raw)/bounds).max(0).values.tolist())))

@torch.no_grad()
def report(ns):
    torch.set_num_threads(1)
    ids,x=inputs(Path('audit/f200b_reference'))
    body,depth,mem=x['body'],x['depth'],x['feedback_memory']
    assert body.shape==(4704,768)
    path=Path('pilots/gpu1_physxfit_200')
    feedback,_,recipe,_=export_residual.prepare(path)
    hw=controller(read(path/'after1/hardware.json'))
    torch.testing.assert_close(hw['scale'],feedback.scale,rtol=2.e-6,atol=1.e-7)
    q=hw['nominal']+body[:,275:304].double()
    dq=body[:,507:536].double()/.05
    context=torch.stack((depth[:,-1].mean((1,2)),mem[:,0],body[:,69],mem[:,1].double()*.02),1)
    walking=body[:,69]>0
    up=x['slot']%2==0
    groups={'up':walking&up,'down':walking&~up,'standing':~walking}
    def group(action):
        return {k:summarize(hw,q,dq,action.double(),mask,.01,.5) for k,mask in groups.items()}
    result=dict(sources=ids,injected_angle_rad=.01,injected_velocity_rad_s=.5,drawn=group(x['raw_action']),mean={})
    net=ex.StairMeanPolicy().eval()
    for n in ns:
        model=Path(f'pilots/gpu1_f200b_{n}/after1/update-{346+n:06}.pt') if n else Path(os.environ['G1_EARLY_UPDATE'])
        digest=sha(model)
        assert digest==(read(model.with_suffix('.json'))['checkpoint_sha256'] if n else recipe['base'])
        data=ex._load_checkpoint(model)
        net.load_state_dict(data['mean_policy'])
        mu=torch.cat([net(b,z) for b,z in zip(body.split(256),depth.split(256),strict=True)])
        mean=feedback(mu,q,context)
        if not n:
            std=data['log_std'].exp()
            dist=torch.distributions.Independent(torch.distributions.Normal(mean,std),1)
            diff=float(abs(dist.log_prob(x['raw_action'])-x['old_log_prob']).max())
            assert diff<.0003
            result['old_logp_error']=diff
        result['mean'][str(n)]=dict(checkpoint=digest,**group(mean))
    return result


if __name__=='__main__':
    r=report([int(z) for z in sys.argv[1:]])
    assert '0' in r['mean']
    for label,data in [('drawn',r['drawn']),*r['mean'].items()]:
        for direction in ('up','down'):
            part=data[direction]
            print(label,direction,*[part[field]['rows']for field in ('certain','estimate','possible','infeasible')],
                  part['estimate']['axes'])
    Path('reports/gpu1_f200b_demand_'+sys.argv[-1]+'.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
