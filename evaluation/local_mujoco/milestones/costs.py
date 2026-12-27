"""Evaluate training cost equations on local simulation traces, separately from PPO logs."""
import io
import json
from pathlib import Path
import sys
import tarfile
import numpy as np
from verify_ticks import require


def costs(q,dq,bounds,joints,hz,rejected):
    lo,hi,_,_,speed,_=bounds
    inset=.05*(hi-lo)
    knees=[joints.index(f'{k}_knee_joint') for k in ('left','right')]
    # A rejected hardware sample pays speed cost but earns no angle cost.
    x=q[:-1] if rejected else q
    a=np.maximum(lo+inset-x,0.)
    a[:,knees]=0.
    general=-12.5*(a+np.maximum(x-hi+inset,0.)).sum(0)/hz
    negative=np.zeros(q.shape[1])
    margin=negative.copy()
    negative[knees]=-90.*np.maximum(-x[:,knees],0.).sum(0)/hz
    margin[knees]=-15.*np.maximum(.05-x[:,knees],0.).sum(0)/hz
    velocity=-np.maximum(np.abs(dq)-.9*speed,0.).sum(0)/hz
    return np.stack((general,negative,margin,velocity))


def contacts(z,record):
    c=z['contacts']
    bodies=z['body_names'].tolist()
    geoms=z['geom_names'].tolist()
    feet=np.full(len(bodies),-1)
    for i,side in enumerate(('left','right')):
        feet[bodies.index(side+'_ankle_roll_link')]=i
    surfaces=np.full(len(geoms),10)
    for i in range(10):
        surfaces[geoms.index('iic_tread_'+str(i+1))]=i
    t,b,g=c[:,:3].astype(int).T
    step=record['hz']//50
    mask=((t-1)%step==0)&(feet[b]>=0)&(c[:,4]>=.95)
    index=((t[mask]-1)//step,surfaces[g[mask]],feet[b[mask]])
    m=np.zeros((len(z['control']),11,2,4))
    # Normal-force weighted center and speed, only at the first physics substep.
    for axis,value in enumerate((c[:,3],c[:,3]*c[:,5],c[:,3]*c[:,6])):
        np.add.at(m[...,axis],index,value[mask])
    threshold=.1*record['weight_n']
    f=m[:,:10,:,0]
    x,y=(m[:,:10,:,i]/np.maximum(f,1e-9) for i in (1,2))
    start=1.+np.arange(10)[None,:,None]*.29
    edge=(x<start+.015)|(x>start+.29-.015)|(np.abs(y)>.65-.015)
    penalty=-.08*int(((f>=threshold)&edge).any(axis=1).sum())
    slide=None
    if 'contact_extra' in z:
        v=z['contact_extra']
        v=v[(v[:,3]>0)&(v[:,0]<=record['steps']-int(record['outcome']=='guard'))]
        require(np.array_equal(v[:,:8],c[:,:8]),'contact order')
        np.add.at(m[...,3],index,c[mask,3]*np.linalg.norm(v[mask,11:13],axis=1))
        load=m[...,0].sum(axis=1)
        active=load>=threshold
        slide=-.008*float((m[...,3].sum(axis=1)[active]/load[active]).sum())
    return penalty,slide


def assess(z):
    r=json.loads(str(z['record']))
    names=z['joint_names'].tolist()
    q,dq,_=np.split(z['state'],3,axis=1)
    numbers=costs(q,dq,z['bounds'],names,r['hz'],r['outcome']=='guard')
    axis=dict(zip(names,numbers.T.tolist()))
    u=z['control']
    vxy=np.square(u[:,4]-u[:,1])+np.square(u[:,5])
    edge,slide=contacts(z,r)
    done=r['outcome']=='complete'
    fail=r['outcome'] not in ('timeout','complete')
    terms=dict(general=0.,negative=0.,margin=0.,velocity=0.)
    terms.update(zip(terms,numbers.sum(1).tolist()))
    terms.update(step=1.5*r['level'],destination=4.*(r['arrive'] is not None),
                 failure=-10.*fail,flat=1.5*done,time=-.004*len(u),
                 deadline=-2.*(r['outcome']=='timeout'),leg=-.5*len(r['events']),
                 action_rate=-.0001*float(np.square(np.diff(u[:,36:],axis=0)).sum()),
                 track_xy=.01*float(np.expm1(-vxy/.25).sum()),edge=edge,slide=slide)
    known=sum(v for v in terms.values() if v is not None)
    # Standing bonus in [0,.5]. Each unrecorded yaw term is in [-.01,0].
    # If slide speed was not saved, we have only an upper bound on total reward.
    return dict(id=r['id'],di=r['di'],outcome=r['outcome'],joint=axis,terms=terms,
                low=known-.01*len(u) if slide is not None else None,high=known+.5)


def aggregate(records):
    n=len(records)
    axis={name:np.mean([r['joint'][name] for r in records],axis=0).tolist()
          for name in records[0]['joint']}
    totals={}
    for term in records[0]['terms']:
        vals=[r['terms'][term] for r in records]
        totals[term]=None if None in vals else sum(vals)/n
    success=[r for r in records if r['outcome']=='complete']
    failed=[r for r in records if r['outcome']!='complete']
    comparisons=[(f,s) for f in failed for s in success if f['low'] is not None and s['low'] is not None]
    safe=[r for r in success if r['safe'] and r['low'] is not None]
    unsafe=[r for r in success if not r['safe'] and r['low'] is not None]
    return dict(n=n,mean_by_joint=axis,means=totals,compared=len(comparisons),
                unsafe_pairs=len(safe)*len(unsafe),
                unsafe_higher=sum(f['low']>s['high'] for f in unsafe for s in safe),
                safe_higher=sum(s['low']>f['high'] for f in unsafe for s in safe),
                failure_higher=sum(f['low']>s['high'] for f,s in comparisons),
                success_higher=sum(s['low']>f['high'] for f,s in comparisons))


def audit(d):
    records=[]
    with tarfile.open(d/'traces.tar','r|*') as f:
        for member in f:
            if not member.name.endswith('.npz'):
                continue
            with np.load(io.BytesIO(f.extractfile(member).read()),allow_pickle=False) as z:
                records.append(assess(z))
    finalize(d,records)


def finalize(d,records):
    require(len(records)==len(set(r['id'] for r in records))==200,'panel')
    torso=json.loads((d/'torso.json').read_text()) if (d/'torso.json').is_file() else {}
    safety={r['id']:r['safe'] for r in map(json.loads,(d/'details.jsonl').read_text().splitlines())}
    require(len(safety)==200,'strict results')
    for row in records:
        row['safe']=safety[row['id']]
        values=torso.get(row['id'])
        if values:
            require(values['error']<1.e-6,'torso velocity')
            row['terms'].update(yaw=values['yaw'],standing=values['standing'])
            if row['terms']['slide'] is not None:
                row['low']=row['high']=sum(row['terms'].values())
    a={di:aggregate([r for r in records if r['di']==di]) for di in ('UP','DOWN')}
    require(all(v['n']==100 for v in a.values()),'direction')
    (d/'costs.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records))
    (d/'costs.json').write_text(json.dumps(a,indent=2,allow_nan=False)+'\n')
    print(d,[(k,j['compared'],j['failure_higher'],j['success_higher']) for k,j in a.items()],flush=True)


if __name__=='__main__':
    for path in sys.argv[1:]:
        audit(Path(path))
