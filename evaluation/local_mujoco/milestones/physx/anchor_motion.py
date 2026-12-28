"""Compare learned action moves with the original safety correction and public anchor on held inputs."""
from pathlib import Path
import json
import os
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from feedback_drift import inputs, read, ex, export_residual
sys.path.insert(0,str(Path('physx/code').resolve()))
from simulation.policy.training_prep.stair_network import StairMeanPolicy


def alignment(delta,reference):
    def rms(a):
        return a.square().mean().sqrt()
    if not bool(reference.any()) or not bool(delta.any()):
        return dict(cosine=None,projected_fraction=None,reference_rms=float(rms(reference)),
                    remaining_rms=float(rms(reference-delta)))
    error = float((delta*reference).sum()/reference.square().sum())
    return dict(cosine=float((delta*reference).mean()/(rms(delta)*rms(reference))),
                projected_fraction=error,reference_rms=float(rms(reference)),
                remaining_rms=float(rms(reference-delta)))


@torch.no_grad()
def contrast(n):
    torch.set_num_threads(1)
    _,x=inputs(Path('audit/f200b_reference'))
    body = x['body']
    depth = x['depth']
    mem = x['feedback_memory']
    orig = Path(os.environ['G1_EARLY_UPDATE'])
    current = Path(f'pilots/gpu1_f200b_{n}/after1/update-{346+n:06}.pt')
    hw = read(Path('boundary/gpu1_u1250/after1/hardware.json'))
    index = np.argsort(hw['actor_indices'])
    nominal=(torch.tensor(hw['q_default_rad'])*torch.tensor(hw['actor_to_physx_sign']))[index]
    q=nominal.double()+body[:,275:304].double()
    ctx=torch.stack((depth[:,-1].mean((1,2)),mem[:,0],body[:,69],mem[:,1].double()*.02),1)
    correction,_,recipe,model=export_residual.prepare(Path('pilots/gpu1_physxfit_200'))
    assert ex.sha256_file(orig)==recipe['base']
    assert ex.sha256_file(current)==read(current.with_suffix('.json'))['checkpoint_sha256']
    start=ex.StairMeanPolicy().eval()
    end=ex.StairMeanPolicy().eval()
    for net,ck in [(start,orig),(end,current)]:
        net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['mean_policy'])
    public=StairMeanPolicy(Path('physx/lib/stair-model')).eval()
    def response(net):
        return torch.cat([net(b,d)for b,d in zip(body.split(256),depth.split(256),strict=True)])
    prior = response(public)
    plain = response(start)
    learned = response(end)
    before,after = [correction(k,q,ctx)for k in (plain,learned)]
    active = body[:,69]>0
    up = x['slot']%2==0
    result={}
    for name,selector in [('stand',~active),('up',up&active),('down',~up&active)]:
        dx=(after-before)[selector].double()
        undo=(plain-before)[selector].double()
        anchor=(prior-before)[selector].double()
        # Same squared error used by the learner, before multiplication by the anchor coefficient.
        a0=anchor.square().mean()
        a1=(anchor-dx).square().mean()
        result[name]=dict(undo=alignment(dx,undo),anchor=alignment(dx,anchor),
                          loss_before=float(a0*.5*.005/.05**2),loss_after=float(a1*.5*.005/.05**2),
                          n=int(selector.sum()))
    return result


if __name__=='__main__':
    out={}
    for i in sys.argv[1:]:
        out[i]=contrast(int(i))
        for k,t in out[i].items():
            print(i,k,'anchor',round(t['anchor']['cosine'],3),'undo',(None if t['undo']['cosine'] is None else round(t['undo']['cosine'],3)),
                  'loss',round(t['loss_before'],6),round(t['loss_after'],6))
    Path('reports/gpu1_f200b_'+sys.argv[-1]+'_alignment.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
