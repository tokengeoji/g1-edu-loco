"""Use previously archived states for kinematics only. No stepping, no action generation."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


def reconstruct(gravity, omega):
    """Relative ZYX yaw from local projected unit gravity and body rates, 50 Hz."""
    g = gravity[:,1:]
    norm = (g*g).sum(axis=1)
    if not np.isfinite(g).all() or not np.isfinite(omega).all() or norm.min() < 1.e-4:
        raise ValueError('invalid attitude or near-vertical pitch')
    speed = -(g*omega[:,1:]).sum(axis=1)/norm
    return np.r_[0., np.cumsum(.01*(speed[1:] + speed[:-1]))]


def critic_heading(rows):
    """Replace only zero-padded Critic inputs. Use 0.20 s as the common yaw reference."""
    if rows.ndim!=2 or rows.shape[1]!=796:
        raise ValueError('critic feature shape')
    result = rows.copy()
    result[:,788:792] = 0.
    cuts = np.flatnonzero((rows[1:,793:795] != rows[:-1,793:795]).any(1))+1
    for seq in np.split(result,cuts):
        ticks = seq[:,795]
        if (not 40<=ticks[0]<=56 or ticks[0]%4 or not (np.diff(ticks)==20).all()):
            raise ValueError('critic support clock')
        # Consecutive snapshots are five decisions apart; reuse their shared three samples.
        hist = seq[:,:48].reshape(len(seq),2,8,3)
        if not np.array_equal(hist[1:,:,:3],hist[:-1,:,5:]):
            raise ValueError('broken IMU history')
        tail = hist[1:,:,3:].transpose(1,0,2,3).reshape(2,-1,3)
        omega,gravity = np.concatenate((hist[0],tail),axis=1).astype(float)
        if not np.allclose(np.linalg.norm(gravity,axis=1),1.,rtol=0.,atol=1.e-5):
            raise ValueError('critic projected gravity')
        yaw = reconstruct(gravity,omega/.25)
        angle = yaw[7::5]-yaw[7-int((ticks[0]-40)/4)]
        seq[:,788],seq[:,789] = np.sin(angle), np.cos(angle)-1.
    return result


def sample(mj, m, d, z):
    r = json.loads(z['record'].item())
    i = m.body('torso_link').id
    qidx = [m.joint(k).qposadr[0] for k in z['joint_names']]
    vidx = [m.joint(k).dofadr[0] for k in z['joint_names']]
    root, raw, pose, ctrl = (z[k] for k in ('root','state','pose','control'))
    hz = r['hz']
    if hz%50 or not np.array_equal(ctrl[:,0],np.arange(len(ctrl))):
        raise ValueError('clock')
    y, gravity, omega = [], [], []
    p_error = v_error = 0.
    # The first complete recorded interval ends at 20 ms. Use it as yaw zero.
    for u in range(1,len(ctrl)):
        t = u*(hz//50)-1
        d.qpos[:7],d.qvel[:6] = root[t,:7],root[t,7:13]
        d.qpos[qidx],d.qvel[vidx] = raw[t,:29],raw[t,29:58]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_comVel(m,d)
        vel = np.empty(6)
        mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_XBODY,i,vel,1)
        rot = d.xmat[i].reshape(3,3)
        gravity.append(-rot[2])
        omega.append(vel[:3])
        y.append(np.arctan2(rot[1,0],rot[0,0]))
        p_error = max(p_error, max(abs(d.xpos[i]-pose[t,:3])))
        v_error = max(v_error, max(abs(rot@vel[3:]-ctrl[u,4:7])))
    if p_error>1.e-6 or v_error>1.e-5:
        raise ValueError('kinematics do not match recorded position or world velocity')
    if 'actor_imu' in z:
        a = z['actor_imu'][1:].astype(float)
        np.testing.assert_allclose(a[:,3:],gravity,rtol=0.,atol=1.e-6)
        np.testing.assert_allclose(a[:,:3]/.25,omega,rtol=1.e-6,atol=1.e-6)
        gravity, omega = a[:,3:], a[:,:3]/.25
    estimate = np.rad2deg(reconstruct(np.array(gravity),np.array(omega)))
    truth = np.rad2deg(np.unwrap(y)-y[0])
    err = abs(estimate-truth)
    at = {}
    for j, stamp in enumerate(r['passed'],1):
        # Most recent available decision at the support time, never the following one.
        ix = min(len(estimate),round(stamp*hz)//(hz//50))-1
        if ix<0:
            raise ValueError('support predates initial orientation')
        at[j] = [float(estimate[ix]),float(truth[ix])]
    return dict(label=r['di'], actor_imu='actor_imu' in z,
                exit_after=r['outcome']=='exit' and r['arrive'] is not None,
                completion=r['outcome']=='complete', max_position_m=p_error, max_velocity_m_s=v_error,
                decisions=len(err), mae_deg=float(err.mean()), max_deg=float(err.max()), at=at)


def stats(rows):
    if not rows:
        return dict(n=0)
    result = dict(n=len(rows), decisions=sum(r['decisions'] for r in rows),
                  mean_episode_mae_deg=float(np.mean([r['mae_deg'] for r in rows])),
                  worst_deg=max(r['max_deg'] for r in rows), treads={})
    for j in range(1,11):
        pairs = [r['at'][j] for r in rows if j in r['at']]
        if pairs:
            pred,truth = np.median(pairs,axis=0).tolist()
            result['treads'][j] = dict(n=len(pairs), estimate_deg=pred, reference_deg=truth)
    return result


def run(path, stream):
    import mujoco as mj
    m = mj.MjModel.from_xml_path(str(path))
    d = mj.MjData(m)
    rows = {}
    with tarfile.open(fileobj=stream,mode='r|*') as arc:
        for obj in arc:
            if obj.name.endswith('.npz'):
                with np.load(io.BytesIO(arc.extractfile(obj).read()),allow_pickle=False) as z:
                    rows[obj.name] = sample(mj,m,d,z)
    out = dict(model_sha=hashlib.sha256(path.read_bytes()).hexdigest(), version=mj.__version__,
               direct_observations=sum(r['actor_imu'] for r in rows.values()),
               max_position_m=max(r['max_position_m'] for r in rows.values()),
               max_velocity_m_s=max(r['max_velocity_m_s'] for r in rows.values()))
    for name in ('UP','DOWN'):
        group = [r for r in rows.values() if r['label']==name]
        if len(group)!=100:
            raise ValueError('unpaired panel')
        out[name] = dict(all=stats(group),exit_after=stats([r for r in group if r['exit_after']]),
                         completion=stats([r for r in group if r['completion']]))
    return out


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),sys.stdin.buffer),indent=2,allow_nan=False))
