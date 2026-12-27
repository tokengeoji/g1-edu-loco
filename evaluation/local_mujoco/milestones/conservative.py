"""Audit successful trials against independent landing and nonfoot diagnostics."""
from pathlib import Path
import sys,tarfile,io,json
from collections import defaultdict,Counter
import numpy as np
for name in sys.argv[1:]:
 d=Path(name)
 rows={x['id']:x for x in map(json.loads,open(d/'details.jsonl'))}
 stats=defaultdict(Counter)
 details=[]
 with tarfile.open(d/'traces.tar','r|*') as f:
  for entry in f:
   if not entry.name.endswith('npz'):continue
   a=rows[Path(entry.name).stem]
   if not a['safe']:continue
   s=stats[a['di']];s['safe']+=1
   with np.load(io.BytesIO(f.extractfile(entry).read())) as z:
    r=json.loads(str(z['record']))
    p=z['pose'];n=r['steps'];hz=r['hz']
    names=z['body_names'].tolist();g=z['geom_names'].tolist()
    c=z['contact_extra']
    foot=np.full(len(names),-1)
    for i,side in enumerate(('left','right')):
     foot[names.index(side+'_ankle_roll_link')]=i
    body=c[:,1].astype(int)
    extra=c[foot[body]<0]
    if len(extra):
     s['any_manifold']+=1
     if min(extra[:,-1])<=0:s['nonfoot_touch']+=1
    t0=round(r['arrive']*hz)-1
    minimum=float(p[t0:,3].min())
    if minimum<.8:s['landing_tilt']+=1
    if (p[t0:,1].__abs__()>=.65).any():s['landing_edge']+=1
    if p[-1,0]-p[t0,0]<1:s['walk_short']+=1
    advance=np.diff(p[t0::max(1,round(.2*hz)),0])
    if (advance<=0).any():s['backward_200ms']+=1
    if sum(x in 'LR' for x in a['seq'])<10:s['short_sequence']+=1
    if any(a['seq'][k]==a['seq'][k+1] for k in range(9)):s['repeat_foot']+=1
    if a['vertical_support'] is False:s['vertical']+=1
    if a['axis']['raw_target']:s['raw_before_clipping']+=1
    dest=np.zeros((n,2))
    ii=(c[:,2]==g.index('iic_landing'))&(c[:,4]>=.95)&(c[:,3]>0)&(foot[body]>=0)&(c[:,5]>=3.9-1e-6)
    np.add.at(dest,(c[ii,0].astype(int)-1,foot[body[ii]]),c[ii,10])
    held=dest[t0:]>=.35*r['weight_n']
    idx=np.arange(1,len(held)+1)[:,None];streak=idx-np.maximum.accumulate(np.where(held,0,idx),axis=0)
    if not (streak.max(0)>=round(.04*hz)).all():s['landing_cop']+=1
    details.append(dict(id=r['id'],nonfoot_geom=len(extra),minimum_upright=minimum,
                      flat_x=float(p[-1,0]-p[t0,0]),period_dx_min=float(advance.min()),
                      longest_flat_vertical_ms=(1000*streak.max(0)/hz).tolist()))
 assert len(details)==sum(a['safe'] for a in rows.values())==len(set(x['id'] for x in details))
 print(d,dict(stats),flush=True)
 (d/'conservative.json').write_text(json.dumps(dict(aggregate=stats,episodes=details),allow_nan=False))
