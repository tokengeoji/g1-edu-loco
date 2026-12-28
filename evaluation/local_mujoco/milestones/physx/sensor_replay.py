"""Replay a recorded observation with one changed sensor input. No connection to a robot or a simulator."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from compare_mirror import load_policy, PARENT


def imu(q,v):
    def local(a):
        xy = 2*np.cross(q[...,1:],a)
        return a-q[...,:1]*xy+np.cross(q[...,1:],xy)
    return np.concatenate((local(v)*.25,local(np.broadcast_to([0.,0.,-1.],v.shape))),axis=-1)


def waist(root,torso,joints,rates):
    """Check the yaw, roll, pitch joint chain in the measured engine coordinates."""
    orientation = Rotation.from_quat(root[:,[4,5,6,3]])
    angular = root[:,10:13].astype(float)
    for j,k in enumerate((2,0,1)):
        axis = np.eye(3)[k]
        angular += orientation.apply(rates[:,j,None]*axis)
        orientation *= Rotation.from_rotvec(joints[:,j,None]*axis)
    delta = (orientation.inv()*Rotation.from_quat(torso[:,[4,5,6,3]])).magnitude()
    error = np.linalg.norm(angular-torso[:,10:13],axis=1)
    assert delta.max()<2.e-6 and error.max()<1.e-5
    return dict(angle_rad=float(delta.max()),omega_rad_s=float(error.max()))


def read_data(tag,hw):
    root = Path('physx/roll_u1250'+tag)
    meta = json.loads((root/'sample.json').read_text())
    assert meta['test']['arm']=='parent' and meta['update']==1250 and meta['joints']==hw['order_physx']
    rows = []
    for i,w in enumerate(meta['windows']):
        for k in ('batch','ticks'):
            assert sha256((root/f'{k}{i}.npz').read_bytes()).hexdigest()==w[k]
        with np.load(root/f'batch{i}.npz') as z:
            x = z['critic_input'][:,:768].reshape(420,14,768)
            age = z['episode_tick'].reshape(420,14)
            depth = z['depth_frames'][z['depth_index']].reshape(420,14,8,18,32)
        with np.load(root/f'ticks{i}.npz') as z:
            torso = np.concatenate((z['torso_pose'],z['torso_vel']),axis=-1)
            q = z['q']
            rows.append((x,age,depth,q[3::4],z['dq'][3::4],z['root'][3::4],torso[3::4],q[2::4],torso[2::4]))
    x,age,depth,*observed = [np.concatenate(group) for group in zip(*rows)]
    q,dq,root,torso,q_prev,t_prev = [np.roll(a,1,axis=0) for a in observed]
    idx = [hw['order_physx'].index('waist_'+k+'_joint') for k in ('yaw','roll','pitch')]
    keep = age>0
    valid = x[:,:,69]>0
    assert np.array_equal(valid,age>=200)
    check = waist(root[keep],torso[keep],q[keep][:,idx],dq[keep][:,idx])
    order = np.argsort(hw['actor_indices'])
    q0,sign = (np.array(hw[k],np.float32)[order] for k in ('q_default_rad','actor_to_physx_sign'))
    joint = (q[:,:,order]-q0)*sign
    current = imu(torso[:,:,3:7],torso[:,:,10:])
    recent = np.concatenate((x[:,:,21:24],x[:,:,45:48]),axis=-1)
    errors = dict(gyro=4*(recent-current)[:,:,:3],gravity=(recent-current)[:,:,3:],
                  q=x[:,:,275:304]-joint,dq=x[:,:,507:536]*20-dq[:,:,order]*sign)
    check.update(seed=meta['seed'],active=int(keep.sum()),sensor={})
    for k,limit in zip(errors,(.2,.05,0.,.5)):
        a = errors[k][keep]
        check['sensor'][k] = dict(peak=float(abs(a).max()),std=float(a.std()),mean=float(a.mean()))
        assert np.isfinite(a).all() and abs(a).max()<=limit+2.e-5
    assert np.count_nonzero(errors['q'][keep])==0
    for j in (0,24,48,72,304,536):
        width = 3 if j<72 else 29
        sequence = x[:,:,j:j+8*width]
        np.testing.assert_array_equal(sequence[:,:,:-width][keep],np.roll(sequence,1,axis=0)[:,:,width:][keep])
    rng = np.random.default_rng(71000+meta['seed'])
    noise = rng.uniform(-.01,.01,joint.shape)
    bias = np.zeros_like(noise)
    for t in range(len(age)):
        bias[t] = np.where(keep[t,:,None],bias[t-1],rng.uniform(-.01,.01,joint.shape[1:]))
    # Use a time-consistent perturbation. A history slot representing the same sample gets the same change.
    changes = dict(q_noise=noise,q_offset=bias,q_late=(q_prev-q)[:,:,order]*sign,
                   imu_late=imu(t_prev[:,:,3:7],t_prev[:,:,10:])-current,
                   pelvis=imu(root[:,:,3:7],root[:,:,10:])-current)
    ti,li = np.where(valid)
    times = ti[:,None]+np.arange(-7,1)
    np.testing.assert_array_equal(age[times,li[:,None]],age[ti,li,None]+4*np.arange(-7,1))
    directions = np.asarray(meta['directions'])[li]
    deltas = {k:v[times,li[:,None]].astype(np.float32) for k,v in changes.items()}
    return x[valid],depth[valid],directions,deltas,check


@torch.no_grad()
def study(tags='chlq'):
    hw = json.loads((PARENT/'hardware.json').read_text())
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    models = {n:load_policy(n).eval().to(device) for n in (0,346,1000,1050,1250)}
    idx = np.array(hw['actor_indices'])
    names = hw['order_physx']
    legs = np.array([any(t in name for t in ('hip_','knee_','ankle_')) for name in names])
    q,k,sign,lo,hi = [np.array(hw[key]) for key in (
        'q_default_rad','action_scale_rad','actor_to_physx_sign','position_lower_rad','position_upper_rad')]
    results = dict(order=names,checks={},records={})
    for tag in tags:
        x,y,dirs,deltas,check = read_data(tag,hw)
        results['checks'][tag] = check
        for n,model in models.items():
            # Cache unchanged depth features only. The same model computes body and depth.
            z = torch.as_tensor(y,device=device)
            depth = torch.cat([model.encoder(v) for v in z.split(512)])
            def forward(x):
                b = torch.as_tensor(x,device=device)
                raw = model.actor(torch.cat((b,depth),1))
                return (q+k*sign*raw.cpu().numpy()[:,idx]).clip(lo,hi)
            original = forward(x)
            for field,change in deltas.items():
                altered = x.copy()
                if field.startswith('q_'):
                    altered[:,72:304] += change.reshape(-1,232)
                else:
                    altered[:,:24] += change[:,:,:3].reshape(-1,24)
                    altered[:,24:48] += change[:,:,3:].reshape(-1,24)
                effect = 1000*(forward(altered)-original)
                assert np.isfinite(effect).all()
                for d in ('up','down'):
                    a = effect[dirs==d]
                    row = results['records'].setdefault(n,{}).setdefault(d,{}).setdefault(field,
                          dict(n=0,squared=np.zeros(29),leg_rms_by_seed=[]))
                    row['n'] += len(a)
                    row['squared'] += (a**2).sum(0)
                    row['leg_rms_by_seed'].append(float(np.sqrt((a[:,legs]**2).mean())))
    for record in results['records'].values():
        for d in record.values():
            for stat in d.values():
                mse = stat.pop('squared')/stat['n']
                stat['rms_mrad'] = np.sqrt(mse).tolist()
                stat['leg_mrad'] = float(np.sqrt(mse[legs].mean()))
    return results


if __name__=='__main__':
    print(json.dumps(study(),indent=2,allow_nan=False))
