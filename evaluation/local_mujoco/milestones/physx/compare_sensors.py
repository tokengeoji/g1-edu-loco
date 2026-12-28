"""Validate matched local sensor windows for the old and current frozen training checkpoints."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch
from heading_compare import replay
from ppo_closed import measure, matches, read, require
from simulation.policy.training_prep.stair_network import StairMeanPolicy


def check_angle(folder,hw,seed,width):
    order = np.argsort(hw['actor_indices'])
    default,sign = [np.array(hw[k],dtype='f')[order] for k in ('q_default_rad','actor_to_physx_sign')]
    angles,states,age = [],[],[]
    for i in range(2):
        with np.load(folder/f'batch{i}.npz') as z:
            angles.append(z['critic_input'][:,72:304].reshape(420,14,8,29))
            age.append(z['episode_tick'].reshape(420,14))
        with np.load(folder/f'ticks{i}.npz') as z:
            states.append(z['q'][3::4,:,order])
    a,states,age = [np.concatenate(xs) for xs in (angles,states,age)]
    current = (np.roll(states,1,axis=0)-default)*sign
    eps = np.random.default_rng(71000+seed).uniform(-width,width,current.shape).astype('f')
    keep = age>0
    np.testing.assert_array_equal(a[:,:,7][keep],(current+eps)[keep])
    np.testing.assert_array_equal(a[:,:,:7][keep],np.roll(a,1,axis=0)[:,:,1:][keep])
    err = a[:,:,7][keep]-current[keep]
    return dict(checked=int(keep.sum()),peak=float(abs(err).max()),std=float(err.std()))


def verify(scenarios):
    latest = Path('boundary/gpu1_u1250/after1')
    hw = read(latest/'hardware.json')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = {}
    for seed,keys in scenarios:
        prior = []
        for tag in keys:
            update = 1250 if tag in ('c','h','v','w') else 346
            noisy = tag not in ('c','h','r','s')
            folder = Path('physx')/f'roll_u{update}{tag}'
            source = Path(os.environ['G1_EARLY_UPDATE']) if update==346 else latest/'update-001250.pt'
            data,state = measure(folder,hw)
            data['by_direction'] = {k:dict(v) for k,v in data['by_direction'].items()}
            meta = read(folder/'sample.json')
            test = meta['test']
            check = torch.load(source,map_location='cpu',weights_only=True)
            m = check['metrics']
            require(m['update']==update==meta['update'] and seed==meta['seed'],'identity')
            require(sha256(source.read_bytes()).hexdigest()==test['parent']==meta['checkpoint'],'checkpoint')
            require(meta['source']==read(latest/'update-001250.json')['source_sha256'],'collector mismatch')
            require(test['actor']==m['actor_hash'] and test['critic']==m['critic_hash'] and
                    test['scale']==m['log_std_hash'],'different policies')
            width = .01 if noisy else 0.
            require(test.get('sensor_halfwidth_rad',0.)==width and
                    test.get('joint_seed')==(71000+seed if noisy else None),'sensor settings')
            data['joint_input'] = check_angle(folder,hw,seed,width)
            actor = StairMeanPolicy().eval().to(device)
            actor.load_state_dict(check['mean_policy'])
            if tag in ('fx','fy','cx','cy'):
                from observed_feedback import ObservedFeedback
                name = 'gpu1_physxfit_200' if tag.startswith('f') else 'gpu1_cap10_550'
                actor = ObservedFeedback(actor,Path('pilots')/name).to(device).eval()
                require(test['feedback']==name and test['feedback_sha256']==actor.digest,'feedback identity')
            noise,first,age,_,_,_,cmd = replay(folder,data,actor,check['log_std'].to(device))
            for name,(other,normal,mask,time,speed) in prior:
                same = mask & first
                require(matches(state,other)==int(same.sum()),'unmatched action delay')
                np.testing.assert_array_equal(time[same],age[same])
                np.testing.assert_array_equal(speed[same],cmd[same])
                diff = float(np.abs(noise[same]-normal[same]).max())
                require(diff<2.e-4,'different exploration draws')
                data.setdefault('compared',{})[name] = dict(max_draw_error=diff,decisions=int(same.sum()))
            prior.append((tag,(state,noise,first,age,cmd)))
            out[tag] = data
    return out


if __name__=='__main__':
    print(json.dumps(verify([(31003,'crtv'),(31004,'hsuw')]),indent=2,allow_nan=False))
