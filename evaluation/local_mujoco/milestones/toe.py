"""Forward kinematics in the local MuJoCo container. Read one traces.tar on stdin."""
import io
import json
import sys
import tarfile

import mujoco as mj
import numpy as np

XML='/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml'


def basis(p):
    x=p[:,1]-p[:,0]
    y=p[:,2]-p[:,0]
    z=np.cross(x,y)
    if np.min(np.linalg.norm(z,axis=1))<1e-6:
        raise ValueError('collinear foot and torso origins')
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    z=z/np.linalg.norm(z,axis=1,keepdims=True)
    return np.stack((x,np.cross(z,x),z),axis=2)


def measure(m,d,z,r):
    # The old traces contain world xyz of the torso and two ankle origins,
    # sufficient to recover the root rotation from the joint configuration.
    p=z['pose']
    n=len(p)-int(r['outcome']=='guard')
    pos=np.stack((p[:n,:3],p[:n,4:7],p[:n,7:10]),axis=1)
    q=z['state'][:n,:29]
    indices=[m.joint(k).qposadr[0] for k in z['joint_names'].tolist()]
    bodies=[m.body(k).id for k in ('torso_link','left_ankle_roll_link','right_ankle_roll_link')]
    local=np.empty((n,m.nbody,3))
    rot=np.empty((n,m.nbody,9))
    d.qpos[:7]=[0,0,0,1,0,0,0]
    for t in range(n):
        d.qpos[indices]=q[t]
        mj.mj_kinematics(m,d)
        local[t]=d.xpos
        rot[t]=d.xmat
    vertices=local[:,bodies]
    R=basis(pos)@basis(vertices).transpose(0,2,1)
    origin=pos[:,0]-np.einsum('nij,nj->ni',R,vertices[:,0])
    world=origin[:,None]+vertices@R.transpose(0,2,1)
    axes=R[:,None]@rot[:,bodies].reshape(n,3,3,3)
    err=max(float(np.abs(world-pos).max()),float(np.abs(axes[:,0,2,2]-p[:n,3]).max()))
    if 'root' in z:
        root=z['root'][:n,:7]
        err=max(err,float(np.abs(origin-root[:,:3]).max()))
        # Direct check against saved free-joint pose, up to quaternion sign.
        for t in range(0,n,50):
            a=np.empty(9)
            mj.mju_quat2Mat(a,root[t,3:7].copy())
            err=max(err,float(np.abs(a-R[t].ravel()).max()))
    if err>1e-6:
        raise ValueError(('kinematics',err,r['id']))
    out=[]
    for side,b in enumerate(bodies[1:]):
        ge=np.flatnonzero((m.geom_bodyid==b)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE)
                          &(m.geom_pos[:,0]>0))
        if len(ge)!=2 or not np.allclose(m.geom_size[ge,0],.005):
            raise ValueError('toe collision geometry')
        toe=world[:,side+1,None]+m.geom_pos[ge]@axes[:,side+1].transpose(0,2,1)
        for step,at in enumerate(r['passed']):
            stop=round(at*r['hz'])
            if p[stop-1,10+side]<.35*r['weight_n']:
                continue
            x=1.+step*r['go']
            edge_z=r['rise']*(step+1 if r['di']=='UP' else 10-step)
            heights=[]
            for j,g in enumerate(ge):
                a=toe[:stop,j,0]
                crosses=np.flatnonzero((a[:-1]<x)&(a[1:]>=x))
                if not len(crosses):
                    continue
                t=crosses[0]
                f=(x-a[t])/(a[t+1]-a[t])
                h=(1.-f)*toe[t,j,2]+f*toe[t+1,j,2]-m.geom_size[g,0]-edge_z
                heights.append(float(h))
            if len(heights)==2:
                out.append([step+1,'LR'[side],min(heights)])
    return dict(id=r['id'],direction=r['di'],passed=len(r['passed']),err=err,
                clearance=out,root_recorded='root' in z)


def main():
    m=mj.MjModel.from_xml_path(XML)
    d=mj.MjData(m)
    episodes=[]
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|*') as tar:
        for member in tar:
            if not member.name.endswith('.npz'):
                continue
            with np.load(io.BytesIO(tar.extractfile(member).read()),allow_pickle=False) as z:
                r=json.loads(str(z['record']))
                episodes.append(measure(m,d,z,r))
    if len(set(x['id'] for x in episodes))!=200:
        raise ValueError('incomplete panel')
    stats={}
    for direction in ('UP','DOWN'):
        stats[direction]=[]
        for k in range(1,11):
            a=np.array([h*1000 for x in episodes if x['direction']==direction
                        for level,foot,h in x['clearance'] if level==k])
            stats[direction].append(dict(n=len(a),below_10mm=int((a<10).sum()),
                minimum=float(a.min()) if a.size else None,
                median=float(np.median(a)) if a.size else None))
    print(json.dumps(dict(max_error=max(x['err'] for x in episodes),stats_mm=stats,
                          episodes=episodes),allow_nan=False))


if __name__=='__main__':
    main()
