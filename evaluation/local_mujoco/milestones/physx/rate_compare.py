"""Verify matched closed-loop PPO rollouts after the actor learning-rate comparison."""
from pathlib import Path
import json
import numpy as np
import torch
from hashlib import sha256
from simulation.policy.training_prep.stair_network import StairMeanPolicy
from heading_compare import replay
from ppo_closed import measure, matches, read, require


def validate():
    root = Path('boundary/gpu1_u1250/after1')
    parent = root/'update-001250.pt'
    hardware = read(root/'hardware.json')
    digest = sha256(parent.read_bytes()).hexdigest()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = {}
    for seed,tags in ((31005,'lmn'),(31006,'qpo')):
        prior = {}
        for tag,key,arm in zip(tags,'lmn',('parent','rate','half')):
            folder = Path('physx/roll_u1250'+tag)
            data,state = measure(folder,hardware)
            data['by_direction'] = {d:dict(s) for d,s in data['by_direction'].items()}
            record = data['test']
            require(record['parent']==digest and record['arm']==arm and data['seed']==seed,'incorrect design')
            source = parent if arm=='parent' else Path('physx/roll_u1250'+key+'/probe.pt')
            saved = torch.load(source,map_location='cpu',weights_only=True)
            if arm!='parent':
                require(saved['step']==record and record['input_seeds']==[31003,31004],'inconsistent training data')
                require(record['stats']['optimizer_steps']==20 and record['stats']['post_update_exact_kl']<=.003,
                        'bad update')
                require(len(saved['optimizer']['state'])==23,'missing optimizer state')
                if key=='n':
                    require(record['critic']==out[tags[1]]['test']['critic'],'critic mismatch')
            actor = StairMeanPolicy().eval().to(device)
            actor.load_state_dict(saved['mean_policy'])
            noise,first,age,_,_,_,cmd = replay(folder,data,actor,saved['log_std'].to(device))
            for reference,(other,normal,mask,time,speed) in prior.items():
                same = mask & first
                require(matches(state,other)==int(same.sum()),'delay')
                np.testing.assert_array_equal(time[same],age[same])
                np.testing.assert_array_equal(speed[same],cmd[same])
                err = float(np.abs(noise[same]-normal[same]).max())
                require(err<1.e-4,'exploration')
                data.setdefault('matched',{})[reference] = dict(max_noise_error=err,paired_decisions=int(same.sum()))
            prior[arm] = state,noise,first,age,cmd
            data['model_sha256'] = sha256(source.read_bytes()).hexdigest()
            out[tag] = data
        original,half = [out[k]['test']['stats'] for k in tags[1:]]
        assert original['learning_rate']==2*half['learning_rate']
        assert all(original[k]==half[k] for k in ('critic_lr','accepted_log_std_lr'))
    return out


if __name__=='__main__':
    print(json.dumps(validate(),indent=2,allow_nan=False))
