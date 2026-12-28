"""Check the contents of PPO action history after EDU position clipping on recorded decisions."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from feedback_drift import inputs, read, ex, export_residual


@torch.no_grad()
def evaluate(checkpoint):
    torch.set_num_threads(1)
    names,x = inputs(Path('audit/f200b_reference'))
    b,d,m = x['body'],x['depth'],x['feedback_memory']
    hw = read(Path('boundary/gpu1_u1250/after1/hardware.json'))
    order = np.argsort(hw['actor_indices'])
    sign = torch.tensor(hw['actor_to_physx_sign'])[order]
    nominal = torch.tensor(hw['q_default_rad'])[order]*sign
    scale = torch.tensor(hw['action_scale_rad'])[order]
    low = torch.tensor(hw['position_lower_rad'])[order]*sign
    high = torch.tensor(hw['position_upper_rad'])[order]*sign
    lo,hi = torch.minimum(low,high),torch.maximum(low,high)
    def clamp(a):
        goals = nominal+scale*a
        projected = torch.clamp(goals,lo,hi)
        excess = goals-projected
        return torch.where(excess==0,a,(projected-nominal)/scale),excess
    raw = x['raw_action']
    corrected,error = clamp(raw)
    history = b[:,536:].reshape(-1,8,29)
    # One of every five policy decisions per lane. Follow only uninterrupted segments.
    # A collected action at decision t is slot 3 of the eight previous actions at t+5.
    slot = x['slot'].numpy()
    clock = x['episode_tick'].numpy()
    pairs = []
    for w in range(4):
        for lane in range(14):
            rows = np.flatnonzero((slot==lane)&(np.arange(len(slot))//1176==w))
            assert len(rows)==84
            pairs.extend((i,j) for i,j in zip(rows[:-1],rows[1:]) if clock[j]==clock[i]+20)
    i,j = np.array(pairs).T
    torch.testing.assert_close(raw[i],history[j,3],rtol=0.,atol=0.)
    changed = (error.abs().amax(1)>1.e-6)
    different = (corrected[i]!=history[j,3]).any(1)
    assert (different|~changed[i]).all()
    h,he = clamp(history)
    new = torch.cat((b[:,:536],h.flatten(1)),dim=1)
    pack = torch.load(checkpoint,map_location='cpu',weights_only=True)
    net = ex.StairMeanPolicy().eval()
    net.load_state_dict(pack['mean_policy'])
    fix,_,recipe,path = export_residual.prepare(Path('pilots/gpu1_physxfit_200'))
    assert pack['metrics']['update']==346
    features = torch.cat([net.encoder(part) for part in d.split(256)])
    context = torch.stack((d[:,-1].mean((1,2)),m[:,0],b[:,69],.02*m[:,1].double()),1)
    def outputs(signal):
        mean = net.actor(torch.cat((signal,features),1))
        return fix(mean,nominal.double()+signal[:,275:304].double(),context)
    y,yc = outputs(b),outputs(new)
    delta = 1000*sign*scale*(yc-y)
    moving = b[:,69]>0
    same = (he==0).all((1,2))
    assert (delta[same]==0).all()
    results = {}
    for direction,mask in [('up',moving&(x['slot']%2==0)),('down',moving&(x['slot']%2==1)),('stand',~moving)]:
        use = mask&~same
        observed = error[mask]
        sq = delta[mask].square()
        results[direction] = dict(n=int(mask.sum()),clipped=int(changed[mask].sum()),
          paired=int(mask[i].sum()),paired_clipped=int((mask[i]&changed[i]).sum()),
          history_affected=int(use.sum()),current_max_mrad=float(observed.abs().max()*1000),
          current_rms_mrad=float(observed.square().mean().sqrt()*1000),
          mean_change_rms_mrad=float(sq.mean().sqrt()),max_change_mrad=float(sq.max().sqrt()),
          rms_mrad_by_joint={hw['order_physx'][idx]:float(sq[:,k].mean().sqrt()) for k,idx in enumerate(order)})
    return dict(sources=names,matched=len(pairs),unclipped_exact=int(changed[i].sum()),groups=results)


if __name__=='__main__':
    result = evaluate(Path(sys.argv[1]))
    for d,v in result['groups'].items():
        print(d,{k:round(w,5) for k,w in v.items() if k!='rms_mrad_by_joint'})
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
