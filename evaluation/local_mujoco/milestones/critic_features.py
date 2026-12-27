"""Reconstruct a 792-wide MuJoCo analogue of the sequential critic input."""
import json,tarfile,sys,io
import numpy as np
import mujoco as mj
m=mj.MjModel.from_xml_path('/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml')
d=mj.MjData(m)
torso=m.body('torso_link').id
hw=json.loads(sys.argv[1])
order=np.argsort(hw['actor_indices'])
default=np.array(hw['q_default_rad'])[order]
sign=np.array(hw['actor_to_physx_sign'])[order]


def sample(z):
    r=json.loads(str(z['record']))
    assert r['hz']==200 and r['n']==10
    u=z['control']
    p=z['pose']
    q,dq,_=np.split(z['state'],3,axis=1)
    root=z['root']
    names=z['joint_names'].tolist()
    qidx=[m.joint(k).qposadr[0] for k in names]
    vidx=[m.joint(k).dofadr[0] for k in names]
    # Decision k sees the preceding completed physics tick, never action k.
    end=np.arange(1,len(u))*4-1
    angular=np.empty((len(end),6));rot=np.empty((len(end),3,3))
    for j,t in enumerate(end):
        d.qpos[:7]=root[t,:7]
        d.qvel[:6]=root[t,7:]
        d.qpos[qidx]=q[t]
        d.qvel[vidx]=dq[t]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_comVel(m,d)
        mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_XBODY,torso,angular[j],1)
        rot[j]=d.xmat[torso].reshape(3,3)
    # Compare independent measured velocity and reconstructed local frame.
    assert np.max(np.abs(np.einsum('nij,nj->ni',rot,angular[:,3:])-u[1:,4:7]))<2e-6
    cmd=np.zeros((len(end),3));cmd[:,0]=u[1:,1]
    raw=[angular[:,:3]*.25,-rot[:,2,:],cmd,(q[end]-default)*sign,dq[end]*sign*.05,u[:-1,36:]]
    # One sample per 100 ms, deterministic phase. First history must be complete.
    ix=np.arange(9+(r['index']%5),len(end),5)
    hist=ix[:,None]-np.arange(7,-1,-1)
    body=np.concatenate([x[hist].reshape(len(ix),-1) for x in raw],axis=1)
    assert np.max(abs(body[:,69]-cmd[ix,0]))<1e-6
    t=end[ix]
    up=r['di']=='UP'
    pos=p[t,:3]
    v=angular[ix,3:]
    static=np.broadcast_to(np.array([float(up),float(not up),0.,1.2]),(len(t),4))
    base=np.column_stack((body,1.-(t+1)/7000,static,(pos-[0,0,0 if up else 1.8])/[3.9,.65,1.]))
    feet=p[t,4:10].reshape(len(t),2,3)
    x=feet[:,:,0]
    terrain=np.r_[1.+np.arange(11)*.29,6.4]
    height=.18*np.r_[np.arange(11),10]
    if not up:height=1.8-height
    box=np.minimum(np.searchsorted(terrain,x,side='right'),11)
    dx=terrain[box]-x
    dz=height[np.minimum(box+1,11)]-feet[:,:,2]
    links=z['body_names'].tolist()
    foot=np.full(len(links),-1)
    for s,k in enumerate(('left','right')):
        foot[links.index(k+'_ankle_roll_link')]=s
    c=z['contact_extra']
    f=foot[c[:,1].astype(int)]
    valid=(c[:,3]>0)&(c[:,4]>=.95)&(f>=0)
    indices=(c[valid,0].astype(int)-1,f[valid])
    loads=np.zeros((len(p),2));weighted=np.zeros_like(loads)
    np.add.at(loads,indices,c[valid,3])
    np.add.at(weighted,indices,c[valid,3]*np.linalg.norm(c[valid,11:13],axis=1))
    values=np.column_stack((base,v,np.full(len(t),.29),np.stack([dx,dz],2).reshape(len(t),4),
                  loads[t]/r['weight_n'],weighted[t]/np.maximum(1e-9,loads[t])))
    assert values.shape[1]==788
    when=np.rint(np.array(r['passed'])*200).astype(int)
    level=np.searchsorted(when,t+1,side='right')
    weight=p[:,10:12].max(axis=1)>=.35*r['weight_n']
    count=np.arange(1,len(p)+1)
    streak=count-np.maximum.accumulate(np.where(weight,0,count))
    previous=np.r_[0,when][level]
    dwell=np.minimum(streak[t],t+1-previous)
    dwell[level==10]=0
    assert dwell.max(initial=0)<8
    arrived=t+1>=round(r['arrive']*200) if r['arrive'] is not None else np.zeros(len(t),bool)
    forward=np.where(arrived,np.clip(pos[:,0]-(r['origin'] or 0.),0.,1.),0.)
    extra=np.column_stack((level/10.,dwell/8.,arrived,forward))
    # Only the undiscounted remaining progress and terminal rewards are targeted.
    finish=1.5 if r['outcome']=='complete' else (-2. if r['outcome']=='timeout' else -10.)
    y=(len(when)-level)*1.5+4.*(int(r['arrive'] is not None)-arrived)+finish
    return np.column_stack((values,extra,y,np.full(len(t),r['index']),np.full(len(t),up),t+1)).astype('f')


rows=[]
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|*') as f:
    for member in f:
        if not member.name.endswith('.npz'):continue
        with np.load(io.BytesIO(f.extractfile(member).read()),allow_pickle=False) as z:
            rows.append(sample(z))
assert len(rows)==200
x=np.concatenate(rows)
assert np.isfinite(x).all() and x.shape[1]==796
buffer=io.BytesIO()
np.save(buffer,x,allow_pickle=False)
sys.stdout.buffer.write(buffer.getbuffer())
