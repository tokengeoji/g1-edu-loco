"""Open-loop command replay around downward tread 10. No whole-episode decisions."""
from pathlib import Path
import sys,tarfile,io,json
sys.path.insert(0,'source')
import numpy as np
import mujoco as mj
import raw_eval as e

def scene():
    e.sc.RISER_HEIGHT_M=.18
    e.sc.GOING_M=.29
    e.sc.STEP_COUNT=10
    e.sc.TOTAL_RISE_M=1.8
    e.sc.ARRIVAL_FLAT_LEN_M=2.5
    policy=e.rollout.StairPolicy('gpu1_u346',config_path=e.cfg,verify_public_sha256=False)
    r,boxes,js=e.e._build_robot(e.xml,'DOWN',policy.cfg,terrain_fix='thick_col',mu=1.,pelvis_x_m=.5,
        initial_y_m=0.,initial_yaw_deg=0.,initial_knee_offset_rad=0.,camera_hz=50,camera_delay_s=.02,
        camera_rng=np.random.default_rng(227),landing_hold_s=1.,hw_profile='edu_aligned')
    return r


def replay(r, z, case, steps):
    m,d=r.model,r.data
    m.opt.timestep=.005/steps
    mj.mj_resetData(m,d)
    info=json.loads(str(z['record']))
    assert info['hz']==200 and info['di']=='DOWN' and not info.get('control_delay_ticks')
    names=z['joint_names'].tolist()
    assert names==list(e.rollout.JOINTS)
    assert z['geom_names'][m.geom('iic_tread_10').id]=='iic_tread_10'
    t10=m.geom('iic_tread_10').id
    landing=m.geom('iic_landing').id
    weight=info['weight_n']
    goals=z['control'][:,7:36]
    q,v,tau=np.split(z['state'],3,axis=1)
    root=z['root']
    x=z['contact_extra']
    active=np.flatnonzero((x[:,2]==t10)&(x[:,4]>=.95)&(x[:,3]>0))
    # 20 ms before first relevant contact, through at least 150 ms after completion.
    end=case['ticks'][9]
    idx=active[x[active,0]>case['ticks'][8]]
    assert len(idx)>0
    start=int(x[idx[0],0])-5
    stop=end+30
    assert stop<=len(q) and start>=2 and start<end-7
    d.qpos[:7]=root[start-1,:7]
    d.qvel[:6]=root[start-1,7:]
    d.qpos[r.qidx]=q[start-1]
    d.qvel[r.vidx]=v[start-1]
    d.time=start*.005
    d.qacc_warmstart[:6]=(root[start-1,7:]-root[start-2,7:])*200
    d.qacc_warmstart[r.vidx]=(v[start-1]-v[start-2])*200
    force=np.zeros(6)
    world=[]
    states=[]
    loads=np.zeros(((stop-start)*steps,2,2))
    off=np.zeros_like(loads)
    foot={b:i for i,b in enumerate(r.feet)}
    for t in range(start,stop):
        target=np.clip(goals[t//4],r.limits.lower,r.limits.upper)
        d.ctrl[r.motor]=np.clip(r.kp*(target-d.qpos[r.qidx])-r.kd*d.qvel[r.vidx],r.ctrl_lower,r.ctrl_upper)
        for sub in range(steps):
            k=(t-start)*steps+sub
            mj.mj_step(m,d)
            states.append(np.r_[d.qpos[:7],d.qvel[:6],d.qpos[r.qidx],d.qvel[r.vidx],d.qfrc_actuator[r.vidx],target])
            for i,c in enumerate(d.contact):
                a,b=c.geom
                if m.geom_bodyid[a]==0: ge,body,sign=a,m.geom_bodyid[b],1
                elif m.geom_bodyid[b]==0: ge,body,sign=b,m.geom_bodyid[a],-1
                else:continue
                mj.mj_contactForce(m,d,i,force)
                normal=c.frame[2]*sign
                w=sign*(c.frame.reshape(3,3).T@force[:3])
                world.append([k,ge,body,*c.pos,c.dist,normal,*w,force[0]])
                if body in foot and ge in (t10,landing) and normal>=.95 and force[0]>0:
                    j=int(ge==landing)
                    loads[k,j,foot[body]]+=w[2]
                    lo,hi=(3.9,6.4) if j else (3.61,3.9)
                    if lo-1.e-8<=c.pos[0]<=hi+1.e-8 and abs(c.pos[1])<=.65+1.e-8 and abs(c.pos[2]-.5*c.dist*normal)<1.e-6:
                        off[k,j,foot[body]]+=w[2]
    raw=np.asarray(states)
    meta=dict(first=start+1,last=stop,substeps=steps,dt=m.opt.timestep)
    def held(a):
        x=a>=.35*weight
        c=np.vstack((np.zeros((1,2)),np.cumsum(x,axis=0)))
        w=steps*8
        return bool(np.any(c[w:]-c[:-w]==w))
    meta.update(held=held(loads[:,0]),surface=held(off[:,0]),peak=float(loads[:,0].max()/weight),
                vertical_impulse=float(loads[:,0].sum()*m.opt.timestep/weight))
    if steps==1:
        original=np.column_stack((root[start:stop],q[start:stop],v[start:stop],tau[start:stop]))
        delta=abs(raw[:,:100]-original)
        v0=np.zeros_like(loads)
        for tick,body,geom,fn,nz,px,py,pz,fx,fy,fz,*_ in x[(x[:,0]>start)&(x[:,0]<=stop)]:
            if geom in (t10,landing) and int(body) in foot and fn>0 and nz>=.95:
                v0[int(tick)-start-1,int(geom==landing),foot[int(body)]]+=fz
        meta.update(first_error=float(delta[0].max()),q_error=float(delta[:,13:42].max()),
                    dq_error=float(delta[:,42:71].max()),torque_error=float(delta[:,71:].max()),
                    force_error=float(abs(loads-v0).max()))
    return meta,dict(state=raw,contact=np.asarray(world),load=loads,surface=off)


def main():
    out=Path('output')/sys.argv[1]
    out.mkdir(parents=True,exist_ok=False)
    r=scene()
    cases={v['id']:v for v in map(json.loads,open('details.jsonl')) if v['safe'] and v['di']=='DOWN'}
    n=0
    with (out/'records.jsonl').open('x') as log,tarfile.open(fileobj=sys.stdin.buffer,mode='r|*') as tar:
        for m in tar:
            name=Path(m.name).stem
            if not m.name.endswith('.npz') or name not in cases:continue
            case=cases.pop(name)
            if n>=int(sys.argv[2]):continue
            arrays={}
            with np.load(io.BytesIO(tar.extractfile(m).read()),allow_pickle=False) as z:
                row=dict(id=name,results=[])
                for count in (1,2,5):
                    s,a=replay(r,z,case,count)
                    row['results'].append(s)
                    arrays.update({k+str(count):v for k,v in a.items()})
            np.savez_compressed(out/(name+'.npz'),**arrays)
            log.write(json.dumps(row,allow_nan=False)+'\n')
            log.flush()
            if n<3:print(row,flush=True)
            n+=1
    assert not cases
    print('done',n,flush=True)


if __name__=='__main__':
    main()
