"""Reconstruct torso angular velocity from saved free-joint and articulated states."""
import io
import json
import sys
import tarfile
import mujoco as mj
import numpy as np


def longest(hold):
    t=np.arange(1,len(hold)+1)
    return int((t-np.maximum.accumulate(np.where(hold,0,t))).max(initial=0))


def replay(z,m,d):
    r=json.loads(str(z['record']))
    if 'root' not in z:
        return r['id'],None
    hz=r['hz']
    root=z['root']
    q,dq,_=np.split(z['state'],3,axis=1)
    u=z['control']
    bodies=z['body_names'].tolist()
    start='iic_upper_approach' if r['di']=='DOWN' else 'iic_start_flat'
    surface=z['geom_names'].tolist().index(start)
    foot=np.full(len(bodies),-1)
    for j,side in enumerate(('left','right')):
        foot[bodies.index(side+'_ankle_roll_link')]=j
    c=z['contacts']
    t,b,g=c[:,:3].astype(int).T
    use=(foot[b]>=0)&(g==surface)&(c[:,4]>=.95)
    load=np.zeros((len(q),2))
    np.add.at(load,(t[use]-1,foot[b[use]]),c[use,3])
    p=z['pose']
    valid=(load.min(1)>=.1*r['weight_n'])&(p[:,3]>=.8)&(np.maximum.accumulate(p[:,0])<1.)
    if r['passed']:
        valid[round(r['passed'][0]*hz)-1:]=False
    if r['outcome'] in ('guard','fall','body','exit'):
        valid[-1]=False
    if longest(valid)<hz:
        valid[:]=False
    names=z['joint_names'].tolist()
    qidx=[m.joint(k).qposadr[0] for k in names]
    vidx=[m.joint(k).dofadr[0] for k in names]
    # Controls contain world linear velocity immediately before the decision.
    select=np.arange(1,len(u))*(hz//50)-1
    need=valid.copy()
    need[select]=True
    velocity=np.zeros((len(q),6))
    torso=m.body('torso_link').id
    for i in np.flatnonzero(need):
        d.qpos[:7]=root[i,:7]
        d.qvel[:6]=root[i,7:]
        d.qpos[qidx]=q[i]
        d.qvel[vidx]=dq[i]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_comVel(m,d)
        mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_XBODY,torso,velocity[i],0)
    if not np.allclose(u[0,4:7],0.):
        raise ValueError('initial state')
    err=float(abs(velocity[select,3:]-u[1:,4:7]).max(initial=0.))
    if err>1.e-6:
        raise ValueError((r['id'],err))
    v=velocity[:,3:]
    eligible=valid&(np.linalg.norm(v,axis=1)<=.1)&(abs(velocity[:,2])<=.2)
    standing=.5*int(longest(eligible)>=hz)
    yaw=.01*float(np.expm1(-velocity[select,2]**2/.25).sum())
    return r['id'],dict(yaw=yaw,standing=standing,error=err)


def main():
    m=mj.MjModel.from_xml_path('/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml')
    d=mj.MjData(m)
    rows={}
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|*') as f:
        for item in f:
            if item.name.endswith('.npz'):
                with np.load(io.BytesIO(f.extractfile(item).read()),allow_pickle=False) as z:
                    key,row=replay(z,m,d)
                    rows[key]=row
    if len(rows)!=200:
        raise ValueError('panel')
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    main()
