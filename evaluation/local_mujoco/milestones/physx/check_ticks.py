"""Independently reconstruct local validation from full-rate Isaac Lab PhysX evidence."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np

END=('open','guard','exit','fall','body','complete','timeout')


def read(path):
    return json.loads(path.read_text())


def require(test, message):
    if not test:
        raise ValueError(message)


def crossing(load, start, threshold):
    # No alternating feet in the eight physics samples, including at stair boundaries.
    if len(load)<start+8:
        return None
    good=np.lib.stride_tricks.sliding_window_view(load[start:]>=threshold,8,axis=0).all(axis=-1)
    hits=np.argwhere(good)
    if not len(hits):
        return None
    t,leg=hits[0]
    return start+int(t)+8,int(leg)


def rebuild_contacts(raw,meta):
    n,lanes,surfaces,feet=raw['load'].shape
    require((surfaces,feet)==(14,2),'contact layout')
    require(meta['links'][:2]==['left_ankle_roll_link','right_ankle_roll_link'],'foot order')
    c=raw['contact']
    i,j,k,g,s=c[:,:5].astype(int).T
    require(np.array_equal(c[:,:5],c[:,:5].astype(int)) and (i>0).all() and (i<=n).all(),'bad contact id')
    require((j>=0).all() and (j<lanes).all() and (k>=0).all() and (k<len(meta['links'])).all()
            and (g>=0).all() and (g<len(meta['terrain'])).all() and (s>=0).all(),'bad contact index')
    require(raw['active'][i-1,j].all() and (c[:,5]>=0).all(),'contact outside sample')
    boxes=sorted(set(name for names,ids in meta['terrain'] for name in names))
    normal=np.zeros_like(raw['load'],dtype=np.float64)
    vertical=np.zeros_like(normal)
    positive=c[:,5]>0
    by_surface=np.full(len(c),-1)
    for group,(names,ids) in enumerate(meta['terrain']):
        mask=g==group
        require((s[mask]<len(names)).all(),'bad surface index')
        require(np.isin(j[mask],ids).all(),'cross-lane contact')
        by_surface[mask]=np.array([boxes.index(x) for x in names])[s[mask]]
    require((by_surface>=0).all(),'unknown geometry')
    top=positive&(k<2)&(c[:,11]>=.95)
    key=(i[top]-1,j[top],by_surface[top],k[top])
    np.add.at(normal,key,c[top,5])
    np.add.at(vertical,key,c[top,5]*c[top,11])
    a=raw['active']
    np.testing.assert_allclose(normal[a],raw['load'][a],rtol=0,atol=1e-6)
    body=positive&(k>=2)
    other=defaultdict(list)
    for t,l,b in zip(i[body],j[body],k[body]):
        other[l].append((int(t),meta['links'][b]))
    return boxes,normal,vertical,other


def analyze(d,hardware):
    m=read(d/'meta.json')
    summary=read(d/'summary.json')
    require(read(d/'end.json')['success'] and m['dt']==.005 and m['substeps']==4,'unfinished or wrong clock')
    require(all(v==hardware[k] for k,v in m['robot'].items()),'changed joint mapping')
    require(len(m['indices'])==len(set(m['indices'])),'reused condition')
    raw=defaultdict(list)
    for name,h in sorted(summary['archives'].items()):
        p=d/name
        require(p.parent==d and sha256(p.read_bytes()).hexdigest()==h,'tick archive digest')
        with np.load(p,allow_pickle=False) as z:
            for k in z.files:
                a=z[k]
                require(np.isfinite(a).all(),'invalid '+k)
                raw[k].append(a)
    r={k:np.concatenate(v) for k,v in raw.items()}
    t=summary['ticks']
    require(np.array_equal(r['tick'],np.arange(1,t+1)) and np.array_equal(r['ctrl_tick'],np.arange(0,t,4)),'clock')
    frames=np.arange(len(r['ctrl_tick']))[:,None] + np.arange(-36,0,5)
    require((r['ctrl_depth_ids']==np.maximum(frames,0)[:,:,None]).all(),'history mismatch')
    require((r['ctrl_command'][:,:,0]==.5*(r['ctrl_tick'][:,None]>=200)).all(),'command')
    h=m['robot']
    kp=np.array(h['kp_nm_per_rad'],dtype='f4')
    kd=np.array(h['kd_nm_per_rad_s'],dtype='f4')
    lo=np.array(h['position_lower_rad'])
    hi=np.array(h['position_upper_rad'])
    speed=np.array(h['max_speed_rad_s'])
    torque=np.array(h['max_motor_torque_nm'])
    lower,upper=np.array(hardware['position_trip_urdf_bounds_rad']).T
    valid=r['active']
    preq=np.concatenate((r['init_q'],r['q'][:-1]))
    prev=np.concatenate((r['init_dq'],r['dq'][:-1]))
    pd=kp*(r['applied']-preq)-kd*prev
    np.testing.assert_allclose(r['requested'][valid],pd[valid],rtol=1e-5,atol=2e-5)
    np.testing.assert_allclose(r['torque'][valid],np.clip(pd,-torque,torque)[valid],rtol=1e-5,atol=2e-5)
    current=r['ctrl_applied_target']
    prior=np.concatenate((r['init_q'],current[:-1]))
    delay=r['ctrl_delay']
    require((delay>=0).all() and (delay<=4).all() and (summary['lag'] or not delay.any()),'delay')
    k=np.arange(t)//4
    actual=np.where((np.arange(t)%4)[:,None,None]<delay[k],prior[k],current[k])
    np.testing.assert_array_equal(actual[valid],r['applied'][valid])
    names,normal,vertical,other=rebuild_contacts(r,m)
    out=[]
    for j,id_ in enumerate(m['indices']):
        n=int(valid[:,j].sum())
        require(n>0 and np.array_equal(valid[:,j],np.arange(t)<n),'active discontinuity')
        reason=int(r['reason'][n-1,j])
        require(reason==summary['reason'][j] and reason and not r['reason'][:n-1,j].any(),'termination')
        mass=m['mass'][j]
        threshold=mass*9.81*.35
        ok=n-int(reason in (1,2,3,4))
        passing=[]
        cursor=0
        strict=0
        seq=''
        mixed=0
        for i in range(1,11):
            idx=names.index('iic_tread_'+str(i))
            v=normal[:ok,j,idx]
            f=crossing(v.max(1,keepdims=True),cursor,threshold)
            if f is None:break
            cursor=f[0]
            passing.append(cursor)
            if not (v[cursor-8:cursor]>=threshold).all(0).any():mixed+=1
            if len(seq)==i-1:
                g=crossing(vertical[:ok,j,idx],strict,threshold)
                if g:
                    strict=g[0]
                    seq+='LR'[g[1]]
        require(len(passing)==summary['level'][j],f'{id_} normal count')
        q=r['q'][:n,j]
        vel=r['dq'][:n,j]
        tau=r['torque'][:n,j]
        flags=dict(urdf=np.maximum(lower-q,q-upper),edu=np.maximum(lo-q,q-hi),
                   speed=np.abs(vel)-speed,torque=np.abs(tau)-torque)
        excess={key:{h['order_physx'][l]:[int((w[:,l]>0).sum()),float(w[:,l].max()),int(np.argmax(w[:,l]>0)+1)]
                     for l in np.nonzero((w>0).any(0))[0]} for key,w in flags.items()}
        torso=r['torso_pose'][:n,j]
        pose_up=1-2*(torso[:,4:6]**2).sum(1)
        feet=r['foot_pose'][:n,j]
        x=torso[:,0].astype(float)
        y=torso[:,1].astype(float)-m['lanes'][j]
        here=np.column_stack((x,feet[:,:,0]))
        lateral=np.column_stack((y,feet[:,:,1].astype(float)-m['lanes'][j]))
        inside=bool((here>=0).all() and (here<=6.4).all() and (np.abs(lateral)<.65).all() and not r['floor'][:n,j].any())
        land=names.index('iic_landing')
        ride=vertical[:n,j,land]
        arriv=np.flatnonzero((x>=3.90)&(np.arange(n)+1>=strict)&(normal[:n,j,land].max(1)>=mass*9.81*.1))
        start=int(arriv[0]) if len(seq)==10 and arriv.size else None
        flat=False
        dist=None
        if start is not None:
            dist=float(x[-1]-x[start])
            flat=bool(all(crossing(ride[:,b:b+1],start,threshold) for b in (0,1)) and dist>=1.
                      and pose_up[-1]>=.8 and r['torso_vel'][n-1,j,0]>0 and ride[-1].max()>=.1*mass*9.81
                      and x[-1]>x[max(start,n-41)])
        pitch=r['pitch'][:n,j]
        hits=other[j]
        contact=bool(hits or pitch.any())
        safe=bool(reason==5 and not mixed and not contact and not any(excess.values()) and inside and flat)
        out.append(dict(id=id_,reason=END[reason],ticks=n,strict_steps=len(seq),seq=seq,mixed=mixed,steps=len(passing),
                        passed=passing,dx=dist,flat=flat,safe=safe,contact=contact,inside=inside,
                        force_contacts=dict(Counter(name for _,name in hits)),first=hits[0] if hits else None,
                        pitch_ticks=pitch.sum(0).tolist(),axis=excess,end=[float(x[-1]),float(y[-1]),float(torso[-1,2])],
                        min_up=float(pose_up.min()),forward=float(r['torso_vel'][200:n,j,0].mean()) if n>200 else None))
    table={}
    for direction in ('UP','DOWN'):
        rows=[v for v in out if v['id'].startswith(direction+'_')]
        table[direction]=dict(n=len(rows),general=sum(v['reason']=='complete' for v in rows),safe=sum(v['safe'] for v in rows),
            outcomes=dict(Counter(v['reason'] for v in rows)),contacts=sum(v['contact'] for v in rows),
            foot=[sum(v['strict_steps']>=k for v in rows) for k in range(1,11)],
            no_excess=sum(not any(v['axis'].values()) for v in rows),
            joint={f:dict(Counter(j for v in rows for j in v['axis'][f])) for f in flags},
            body=dict(Counter(name for v in rows for name in v['force_contacts'])),
            pitch=sum(any(v['pitch_ticks']) for v in rows),flat=sum(v['flat'] for v in rows),
            mixed=sum(v['mixed']>0 for v in rows))
    return dict(model=m['model'],rtx=m['rtx'],lag=summary['lag'],ticks=sum(v['ticks'] for v in out),table=table,episodes=out)


if __name__=='__main__':
    hw=read(Path('boundary/gpu1_u1000/after1/hardware.json'))
    for folder in map(Path,sys.argv[1:]):
        report=analyze(folder,hw)
        (folder/'verified.json').write_text(json.dumps(report,allow_nan=False)+'\n')
        print(folder,report['ticks'],report['table'],flush=True)
