"""Cross-check safe episodes using vertical force from nearly horizontal tread faces."""
from collections import Counter
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from support_geometry import contiguous_start
from verify_ticks import require


def audit(z):
    r=json.loads(str(z['record']))
    hz=int(r['hz'])
    c,p=z['contact_extra'],z['pose']
    bw=r['weight_n']
    geo=z['geom_names'].tolist()
    body=z['body_names'].tolist()
    sides=np.full(len(body),-1)
    for i,leg in enumerate(('left','right')):
        sides[body.index(leg+'_ankle_roll_link')]=i
    foot=sides[c[:,1].astype(int)]
    width=round(hz*.04)
    loads=np.zeros((len(p),11,2))
    t=c[:,0].astype(int)-1
    strict=(foot>=0)&(c[:,3]>0)&(c[:,4]>=1.-1e-8)&(abs(c[:,6])<=.65)
    for i in range(11):
        name=f'iic_tread_{i+1}' if i<10 else 'iic_landing'
        xmin=1.+.29*i if i<10 else 3.9
        xmax=1.+.29*(i+1) if i<10 else 6.4
        on=strict&(c[:,2]==geo.index(name))&(c[:,5]>=xmin)&(c[:,5]<=xmax)
        np.add.at(loads[:,i],(t[on],foot[on]),c[on,10])
    first=0
    order=[]
    low=[]
    for i in range(10):
        offset,side=contiguous_start(loads[first:,i],bw*.35,width)
        if offset is None:
            return dict(ok=False,reason='tread_'+str(i+1))
        first+=offset
        order.append('LR'[side])
        low.append(float(loads[first:first+width,i,side].min()/bw))
        first+=width
    flat=loads[:,10]
    arrived=np.flatnonzero((np.arange(len(p))>=max(first-1,round(hz*r['arrive'])-1))&
                           (p[:,0]>=3.9)&(flat.max(1)>=bw*.10))
    if not arrived.size:
        return dict(ok=False,reason='landing')
    a=int(arrived[0])
    stride=round(.2*hz)
    sx=p[a:,0]
    q,dq,tau=np.split(z['state'],3,axis=1)
    lo,hi,edu_lo,edu_hi,speed,torque=z['bounds']
    checks=dict(
        contact=bool((foot>=0).all()),
        posture=bool((p[a:,3]>=.8).all()),
        boundary=bool((abs(p[:,[1,5,8]])<.65).all() and (p[:,[0,4,7]]>=0.).all() and
                      (p[:,[0,4,7]]<=6.4).all()),
        limits=bool(((q>=np.maximum(lo,edu_lo)) & (q<=np.minimum(hi,edu_hi)) &
                     (abs(dq)<=speed) & (abs(tau)<=torque)).all()),
        both=all(contiguous_start(np.column_stack([flat[a:,j],np.zeros(len(sx))]),.35*bw,width)[0] is not None
                 for j in (0,1)),
        standing_load=bool(flat[-1].max()>=.10*bw),
        distance=bool(sx[-1]-sx[0]>=1.),
        forward=bool(len(sx)>stride and (sx[stride:]>sx[:-stride]).all() and
                     r['checked_vx'][-1][0]==len(p) and r['checked_vx'][-1][1]>0))
    bad=[k for k,v in checks.items() if not v]
    return dict(ok=not bad,reason=','.join(bad),minimum_bw=min(low),steps=''.join(order),
                flat_dx=float(sx[-1]-sx[0]),min_upright=float(p[a:,3].min()))


def check(d):
    pending={x['id']:x for x in map(json.loads,open(d/'details.jsonl')) if x['safe']}
    out={}
    with tarfile.open(d/'traces.tar') as f:
        for m in f:
            i=Path(m.name).stem
            if not m.name.endswith('.npz') or i not in pending:
                continue
            rec=pending.pop(i)
            with np.load(io.BytesIO(f.extractfile(m).read()),allow_pickle=False) as z:
                out[i]=dict(direction=rec['di'],**audit(z))
    require(not pending,'missing signed load check')
    summary={}
    for di in ('UP','DOWN'):
        v=[a for a in out.values() if a['direction']==di]
        summary[di]=dict(tested=len(v),confirmed=sum(r['ok'] for r in v),
                         failures=Counter(r['reason'] for r in v if not r['ok']))
        for field in ('minimum_bw','flat_dx','min_upright'):
            summary[di][field]=min((r[field] for r in v if r['ok']),default=None)
    (d/'vertical_faces.json').write_text(json.dumps(dict(aggregate=summary,episodes=out),allow_nan=False))
    print(d.name,[(r['tested'],r['confirmed'],dict(r['failures'])) for r in summary.values()],flush=True)


if __name__=='__main__':
    for path in sys.argv[1:]:
        check(Path(path))
