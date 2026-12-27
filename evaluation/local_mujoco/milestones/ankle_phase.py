"""First limit breaches at the last actionable observation. Describe trajectories, not independent effects."""
from pathlib import Path
import json,sys,io,tarfile,numpy as np
from collections import Counter,defaultdict
def check(d,table):
    rows={r['id']:r for r in map(json.loads,open(d/'details.jsonl'))}
    assert len(rows)==200 and json.load(open(d/'verified.json'))['verified']
    with tarfile.open(d/'traces.tar', 'r|*') as f:
        for m in f:
            if not m.name.endswith('.npz'):continue
            with np.load(io.BytesIO(f.extractfile(m).read()),allow_pickle=False) as z:
                rec=json.loads(str(z['record']))
                k=rec['id'];r=rows.pop(k)
                assert rec['hz']==200 and rec['speed']==.5 and rec['di']==r['di']
                q=z['state'];names=z['joint_names'].tolist()
                lower,upper=z['bounds'][2:4]
                ctrl=z['control']
                extra=z['contact_extra']
                bodies=z['body_names'].tolist()
                for j in range(25,29):
                    ticks=np.flatnonzero((q[:,j]<lower[j])|(q[:,j]>upper[j]))
                    assert bool(len(ticks))==(names[j] in r['axis']['edu'])
                    if not len(ticks):continue
                    t=int(ticks[0]);sg=1 if q[t,j]>upper[j] else -1
                    assert t>=8
                    lim=(upper[j] if sg==1 else lower[j])*sg
                    u=t//4
                    state=q[4*u-1]
                    target=ctrl[u,j+7]
                    clip=np.clip(target,lower[j],upper[j])
                    drift=state[j+29]*sg
                    margin=lim-state[j]*sg
                    flag=margin-.018*drift
                    if j>=27:flag=margin-.020*drift
                    h=4*u-4
                    old_margin=lim-sg*(q[h-1,j]+(.018 if j<27 else .020)*q[h-1,j+29])
                    b=bodies.index(names[j].split('_')[0]+'_ankle_roll_link')
                    leg=extra[(extra[:,1]==b)&(extra[:,3]>0)]
                    recent=leg[(leg[:,0]<=t+1)&(leg[:,0]>4*u)]
                    first_contact=bool(len(recent) and not np.any((leg[:,0]>4*u-4)&(leg[:,0]<=4*u)))
                    over=np.max(np.maximum(q[t:,j]-upper[j],lower[j]-q[t:,j]))
                    assert names[j].endswith('ankle_pitch_joint' if j<27 else 'ankle_roll_joint')
                    table[r['di']+'_'+names[j]].append(dict(
                      sign=sg,level=int(np.searchsorted(r['ticks'],4*u,side='right')),
                      guard=r['outcome']=='guard',tick_in_window=t%4+1,
                      risk=flag<(.03 if j<27 else .054),prior=old_margin<(.03 if j<27 else .054),
                      saturated=target!=clip,toward=(clip-state[j])*sg>0.,away=(clip-state[j])*sg<0.,
                      recent=bool(len(recent)),landing=first_contact,
                      contact_before=any(v['first_s']<=(t+1)/rec['hz'] for v in r['contacts'].values()),
                      angle_margin=margin,pred_margin=flag,velocity=drift,excess=over,raw_margin=lim-sg*target,
                      clipped_margin=lim-sg*clip,applied_ms=5*(t%4+1)))
    assert not rows
def aggregate(dirs):
    t=defaultdict(list);out={}
    for d in dirs:check(Path(d),t)
    for g,items in sorted(t.items()):
        a={'n':len(items)}
        for k in items[0]:
            v=[i[k] for i in items]
            if k in ('sign','level','tick_in_window'):a[k]=dict(Counter(v))
            elif isinstance(v[0],(np.bool_,bool)):a[k]=int(sum(v))
            else:a[k]=np.percentile(v,[10,50,90]).tolist()
        print(g,{k:a[k] for k in ('n','sign','level','risk','prior','saturated','toward','recent','landing','contact_before')},flush=True)
        out[g]=a
    return out
if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(aggregate(sys.argv[2:]),indent=2,allow_nan=False)+'\n')
