"""Independently verify body-only heading feedback, policy likelihood and paired start effects."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from ppo_closed import read, require, measure, matches
from simulation.policy.training_prep.stair_network import StairMeanPolicy
from simulation.policy.training_prep.ppo_rollout import raw_action_distribution


def reconstruct(body, age, pose):
    w,x,y,z = np.moveaxis(pose[:,:,3:].astype(float),-1,0)
    pre = np.roll(np.arctan2(2*(w*z+x*y),1.-2*(y*y+z*z)),1,axis=0)
    moving = body[:,:,69]>0
    require(np.array_equal(moving,age>=200) and not body[:,:,49:72:3].any()
            and not body[:,:,50:72:3].any(),'external command changed')
    gyro = body[:,:,21:24].astype(float)*4
    # Noisy gravity may have a norm other than one.
    y,z = body[:,:,46].astype(float),body[:,:,47].astype(float)
    norm = np.linalg.norm(body[:,:,45:48].astype(float),axis=-1)
    rate = -norm*(y*gyro[:,:,1]+z*gyro[:,:,2])/(y*y+z*z)
    pred,truth = np.zeros_like(rate),np.zeros_like(pre)
    for t in range(1,len(pre)):
        cont = age[t]>200
        pred[t] = (pred[t-1]+.01*(rate[t-1]+rate[t]))*cont
        delta = (pre[t]-pre[t-1]+np.pi)%(2*np.pi)-np.pi
        truth[t] = (truth[t-1]+delta)*cont
    return pred,truth


def motion(folder,body,pose,meta):
    before = []
    total = np.zeros(2)
    for i,w in enumerate(meta['windows']):
        with np.load(folder/f'ticks{i}.npz') as z:
            vel = z['before_velocity'][::4].astype(float)
        before.append(vel)
        vx,vy,wz = vel[:,:,0],vel[:,:,1],vel[:,:,5]
        cmd = body[420*i:420*(i+1),:,69]
        delta = np.stack(((vx-cmd)**2+vy**2,wz**2),-1)
        track = (.01*np.expm1(-delta/.25)).sum((0,1))
        sums = w['raw']['reward_sums']
        np.testing.assert_allclose(track,[sums['track_xy'],sums['track_yaw']],rtol=0,atol=1.e-5)
        total += track
    # Project measured horizontal velocity onto the torso heading and its perpendicular.
    # Only use walking decisions. The immediately preceding physics pose is then available.
    w,x,y,z = np.moveaxis(pose[:,:,3:].astype(float),-1,0)
    yaw = np.roll(np.arctan2(2*(w*z+x*y),1.-2*(y*y+z*z)),1,axis=0)
    vx,vy = np.moveaxis(np.concatenate(before)[:,:,:2],-1,0)
    c,s = np.cos(yaw),np.sin(yaw)
    forward = s*(c*vx+s*vy)
    lateral = c*(c*vy-s*vx)
    np.testing.assert_allclose(forward+lateral,vy,rtol=0,atol=1.e-12)
    return dict(vx=vx,vy=vy,forward_y=forward,lateral_y=lateral,abs_yaw_deg=np.abs(np.degrees(yaw))),total.tolist()


def paired_motion(vectors,mask):
    # Summarize per lane. Retain equal weighting of initial conditions even after early failures.
    out = {k:float(np.mean([v[:,l][m].mean() for l,m in enumerate(mask.T) if m.any()]))
           for k,v in vectors.items()}
    for k in ('vy','forward_y','lateral_y'):
        displacement = (vectors[k]*mask).sum(axis=0)[mask.any(axis=0)]*.02
        out[k+'_mean_m'] = float(displacement.mean())
        out[k+'_positive'] = int((displacement>0).sum())
        out[k+'_negative'] = int((displacement<0).sum())
    out['lanes'] = int(mask.any(axis=0).sum())
    return out


@torch.no_grad()
def replay(folder,record,actor,scale):
    meta = read(folder/'sample.json')
    feedback = meta['test']['arm']=='heading'
    states,ages,poses,ends,log,draws = [],[],[],[],[],[]
    for i in range(2):
        with np.load(folder/f'batch{i}.npz') as z:
            states.append(z['critic_input'][:,:768].reshape(420,14,768))
            ages.append(z['episode_tick'].reshape(420,14))
            ends.append(z['reason'].reshape(420,14))
            if feedback:
                log.append(z['yaw_command'].reshape(420,14,2))
        with np.load(folder/f'ticks{i}.npz') as z:
            poses.append(z['torso_pose'][3::4])
    body,age,pose,end = map(np.concatenate,(states,ages,poses,ends))
    pred,truth = reconstruct(body,age,pose)
    target = (-2*((pred+np.pi)%(2*np.pi)-np.pi)).clip(-1.,1.)
    max_delta = 0.
    if feedback:
        stored = np.concatenate(log)
        max_delta = float(np.abs(stored-np.stack((pred,target),-1)).max())
        require(max_delta<1.e-5,'angular command reconstruction')
        # Independently construct the 8 most recent commands, including zeros after resets.
        for lag in range(8):
            body[lag:,:,71-3*lag] = np.where(age[lag:]>=200+4*lag,stored[:len(body)-lag,:,1],0.)
    worst = 0.
    initial = None
    for i in range(2):
        with np.load(folder/f'batch{i}.npz') as z:
            depth = z['depth_frames'][z['depth_index']]
            b = body[420*i:420*(i+1)].reshape(-1,768)
            if 'feedback_memory' in z:
                memory = z['feedback_memory']
                local_age = z['episode_tick']
                np.testing.assert_array_equal(memory[:,1],(local_age//4-50).clip(min=0))
                np.testing.assert_array_equal((b[:,-29:]==0).all(1),local_age==0)
                if initial is None:
                    initial = np.full(14,np.nan)
                avg = depth[:,-1].mean((1,2)).reshape(420,14)
                sequence = []
                for m,r in zip(avg,local_age.reshape(420,14)):
                    initial = np.where(r==0,m,initial)
                    sequence.append(initial)
                np.testing.assert_allclose(memory[:,0],np.concatenate(sequence),atol=2.e-7,rtol=0.)
                b = np.concatenate((b,memory),axis=1)
            action = z['raw_action']
            ll = z['old_log_prob']
            for j in range(0,len(action),512):
                s = slice(j,j+512)
                convert = lambda v: torch.as_tensor(v[s],device=scale.device)
                mean = actor(convert(b),convert(depth))
                raw = convert(action)
                err = raw_action_distribution(mean,scale).log_prob(raw)-convert(ll)
                require(torch.isfinite(err).all(),'bad policy likelihood')
                worst = max(worst,float(err.abs().max()))
                draws.append(((raw-mean)/scale.exp()).cpu().numpy())
    require(worst<3.e-4,f'action log probability mismatch {worst}')
    record.update(max_log_prob_error=worst,max_command_state_error=max_delta)
    first = (np.cumsum(end!=0,axis=0)-(end!=0))==0
    side = np.roll(pose[:,:,1],1,axis=0)-np.array(meta['lanes_y'])
    for d,summary in record['by_direction'].items():
        lanes = np.array(meta['directions'])==d
        m = (age>=200) & lanes
        errors = np.abs(np.degrees(pred[m]-truth[m]))
        first_done = end[first & lanes]
        summary.update(hardware_stop=int((end[:,lanes]==1).sum()),moving=int(m.sum()),error_mean_deg=float(errors.mean()),
                       error_p95_deg=float(np.percentile(errors,95)),
                       error_max_deg=float(errors.max()),
                       median_abs_relative_yaw_deg=float(np.median(np.abs(np.degrees(truth[m])))),
                       median_abs_side_m=float(np.median(np.abs(side[m]))),
                       first_reasons={str(int(k)):int((first_done==k).sum()) for k in np.unique(first_done) if k},
                       saturated=int((np.abs(target[m])==1.).sum()) if feedback else 0)
    vectors,record['recomputed_track'] = motion(folder,body,pose,meta)
    return np.concatenate(draws).reshape(len(end),14,29),first,age,truth,side,vectors,body[:,:,69]


def main():
    run = Path('boundary/gpu1_u1250/after1')
    hw = read(run/'hardware.json')
    model = run/'update-001250.pt'
    digest = sha256(model.read_bytes()).hexdigest()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(model,map_location='cpu',weights_only=True)
    actor = StairMeanPolicy().eval().to(device)
    actor.load_state_dict(ck['mean_policy'])
    scale = ck['log_std'].to(device)
    out = {}
    for seed,a,b in [(31003,'c','j'),(31004,'h','k')]:
        for tag in (a,b):
            folder = Path('physx/roll_u1250'+tag)
            record,state = measure(folder,hw)
            record['by_direction'] = {d:dict(v) for d,v in record['by_direction'].items()}
            out[tag] = record
            test = record['test']
            require(record['seed']==seed and test['parent']==digest and
                    test['arm']==('parent' if tag==a else 'heading'),'policy mismatch')
            draws,first,age,truth,side,vectors,cmd = replay(folder,record,actor,scale)
            dirs = read(folder/'sample.json')['directions']
            if tag==a:
                orig = state,draws,first,age,truth,side,dirs,vectors,cmd
                continue
            old,noise,mask,steps,baseline,lat,previous,original_motion,original_cmd = orig
            matched = first & mask
            require(dirs==previous and matches(state,old)==int(matched.sum()),'unmatched starts')
            np.testing.assert_array_equal(age[matched],steps[matched])
            np.testing.assert_array_equal(cmd[matched],original_cmd[matched])
            diff = float(np.max(np.abs(noise[matched]-draws[matched])))
            require(diff<1.e-4,'different exploration draws')
            record.update(shared_decisions=int(matched.sum()),max_draw_delta=diff)
            for d,s in record['by_direction'].items():
                m = matched & (age>=200) & (np.array(dirs)==d)
                s.update(paired_moving=int(m.sum()),
                         motion=[paired_motion(x,m) for x in (original_motion,vectors)],
                         paired_abs_yaw_mean_deg=[float(np.abs(np.degrees(x[m])).mean()) for x in (baseline,truth)],
                         paired_abs_side_mean_m=[float(np.abs(x[m]).mean()) for x in (lat,side)])
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
