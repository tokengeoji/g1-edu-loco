"""Compare mirrored mean targets on identical local policy inputs from saved collector windows."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import torch
import onnx
from onnx import numpy_helper
from simulation.isaaclab.stair_policy import _contract_rows
from simulation.isaaclab.stair_symmetry import stair_mirror
from simulation.policy.training_prep.stair_network import StairMeanPolicy


PARENT = Path('boundary/gpu1_u1250/after1')
RELEASE = Path('physx/lib/stair-model')
EARLY = Path('audit/gpu1_u346/exported')


def load_policy(n):
    if n==0:
        return StairMeanPolicy(RELEASE)
    net = StairMeanPolicy()
    if n==346:
        for filename,module,digest in (
            ('0-depth_encoder',net.encoder,'5d3be0cefc8e81e56857f68f6c9efcc697ac7d241f71c9bc10855eef9e39396d'),
            ('actor',net.actor,'8b38401aa8471e3d0a3f0e74eaa8296fad228e7aeafea6ebf080d810ad5c4b81')):
            raw = (EARLY/(filename+'.onnx')).read_bytes()
            assert sha256(raw).hexdigest()==digest
            weights = {w.name:torch.tensor(numpy_helper.to_array(w))
                       for w in onnx.load_model_from_string(raw).graph.initializer}
            module.load_state_dict(weights)
    else:
        root = Path(f'boundary/gpu1_u{n}/after1')
        ck = root/f'update-{n:06}.pt'
        assert sha256(ck.read_bytes()).hexdigest()==json.loads(ck.with_suffix('.json').read_text())['checkpoint_sha256']
        state = torch.load(ck,map_location='cpu',weights_only=True)
        assert all(g.get('symmetry_profile','off')=='off' for g in state['optimizer']['param_groups'])
        net.load_state_dict(state['mean_policy'])
    return net


def contract(mirror):
    hw = json.loads((PARENT/'hardware.json').read_text())
    rows = sorted(_contract_rows().values(),key=lambda r:int(r['actor_index']))
    names = [r['item'] for r in rows]
    order = np.argsort(hw['actor_indices'])
    assert names==[hw['order_physx'][j] for j in order]
    q,scale,sign,lo,hi = [np.asarray(hw[k])[order] for k in (
        'q_default_rad','action_scale_rad','actor_to_physx_sign','position_lower_rad','position_upper_rad')]
    # Independent anatomical check. Pitch, knee and elbow flexion are even. Roll and yaw are odd.
    rev = np.array([names.index(s.replace('left_','right_') if s.startswith('left_')
                               else s.replace('right_','left_')) for s in names])
    parity = np.array([-1. if 'roll' in s or 'yaw' in s else 1. for s in names])
    np.testing.assert_array_equal(mirror.index.cpu(),rev)
    np.testing.assert_array_equal(mirror.action_scale.cpu(),parity)
    np.testing.assert_array_equal(mirror.action_offset.cpu(),np.zeros(29))
    np.testing.assert_allclose(q[rev]*parity,q,atol=1.e-7)
    np.testing.assert_allclose((scale*sign)[rev],scale*sign,atol=1.e-7)
    np.testing.assert_array_equal(lo,np.minimum(lo[rev]*parity,hi[rev]*parity))
    np.testing.assert_array_equal(hi,np.maximum(lo[rev]*parity,hi[rev]*parity))
    return names,q,scale*sign,lo,hi,rev,parity


def sample():
    for tag in 'ch':
        root = Path('physx/roll_u1250'+tag)
        info = json.loads((root/'sample.json').read_text())
        assert info['update']==1250 and info['test']['arm']=='parent'
        for i,w in enumerate(info['windows']):
            path = root/f'batch{i}.npz'
            assert sha256(path.read_bytes()).hexdigest()==w['batch']
            with np.load(path) as z:
                x = z['critic_input'][:,:768]
                y = z['depth_frames'][z['depth_index']]
                direction = np.tile(info['directions'],420)
                keep = (x[:,69]>0)&z['valid']
                yield x[keep],y[keep],direction[keep]


@torch.no_grad()
def measure():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mirror = stair_mirror(device,torch.float32)
    names,q,k,lo,hi,rev,sign = contract(mirror)
    nets = {n:load_policy(n).to(device).eval() for n in [0,346,*range(750,1251,50)]}
    stats = {n:[] for n in nets}
    direct = []
    for x,y,d in sample():
        direct.append(d)
        body,depth = [torch.as_tensor(v,device=device) for v in (x,y)]
        mirrored = mirror.observation(body,depth)
        unmirrored = mirror.observation(*mirrored)
        assert torch.equal(body,unmirrored[0]) and torch.equal(depth,unmirrored[1])
        assert torch.equal(mirrored[1],depth.flip(-1))
        for n,model in nets.items():
            def evaluate(b,h):
                return torch.cat([model(u,v) for u,v in zip(b.split(512),h.split(512),strict=True)]).cpu().numpy()
            a = evaluate(body,depth)
            b = evaluate(*mirrored)
            raw = q+k*a
            reflected = q+k*b
            delta = raw.clip(lo,hi)-sign*reflected[:,rev].clip(lo[rev],hi[rev])
            assert delta.shape==(len(d),29) and np.isfinite(delta).all()
            stats[n].append(delta)
    legs = np.array([any(p in s for p in ('hip_','ankle_','knee_')) for s in names])
    assert legs.sum()==12
    directions = np.concatenate(direct)
    result = dict(names=names,targets='position limited mean, mrad',records={})
    for n,values in stats.items():
        delta = 1000*np.concatenate(values)
        record = {}
        for d in ['up','down']:
            part = delta[directions==d]
            per_window = [float(np.sqrt(np.square(1000*v[ds==d][:,legs]).mean()))
                          for ds,v in zip(direct,values,strict=True)]
            record[d] = dict(count=len(part),rms=np.sqrt((part**2).mean(0)).tolist(),mean=part.mean(0).tolist(),
                             leg_rms=float(np.sqrt((part[:,legs]**2).mean())),windows=per_window)
        result['records'][n]=record
    return result


if __name__=='__main__':
    print(json.dumps(measure(),indent=2,allow_nan=False))
