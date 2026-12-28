"""Verify one full block and optimizer records before reporting."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scale_gradient import decompose
from physx.adapt_report import aggregate,read
d=Path('physx/roll_f200bb')
keep=Path('audit/f200b_scales')
n=int(sys.argv[1])
assert n>=50 and n%50==0
rows=[read(d/f'update-{346+i:06}.json')for i in range(n-49,n+1)]
a=aggregate(rows)
prev=[read(d/f'update-{346+i:06}.json')for i in range(n-99,n-49)] if n>50 else None
r=dict(B=n,training=a,first_ten=aggregate(rows[:10]),last_ten=aggregate(rows[-10:]),previous=aggregate(prev) if prev else None)
records=[]
for end in range(n-50,n+1,5):
 file=keep/f'b{end}.jsonl'
 x=list(map(json.loads,file.read_text().splitlines()))
 records.extend(x if end>n-50 else x[-1:])
assert len(records)==51
for i,t in enumerate(records):
 assert t['update']==n-50+i+346
 if i==0:assert t['sha256']==rows[0]['previous_checkpoint']
 else:assert t['sha256']==rows[i-1]['checkpoint_sha256']
order=read(Path('boundary/gpu1_u1250/after1/hardware.json'))
s,m,v=[np.array([x[k] for x in records])[:,order['actor_indices']] for k in ['scale','m','v']]
steps=np.diff([x['step'] for x in records])
assert all(steps==20)
np.testing.assert_allclose(np.exp(s[1:]).mean(1),[x['mean_std_after']for x in rows],atol=1.e-7,rtol=0.)
np.testing.assert_allclose(np.max(np.abs(np.diff(s,axis=0)),1),[x['max_log_std_change']for x in rows],atol=1.e-7,rtol=0.)
full,pg,bound=decompose(m,v,steps)
r['scale']=dict(gradient=float(np.mean(full)),policy=float(np.mean(pg)),entropy=-.006,clip_norm_bound=float(np.max(bound)),axis={k:dict(before=float(np.exp(s[0,j])),after=float(np.exp(s[-1,j])),policy=float(np.mean(pg[:,j])),zero_entropy_positive=int((pg[:,j]>1e-6).sum()))for j,k in enumerate(order['order_physx'])})
for key in ('training','first_ten','last_ten'):
 q=r[key]
 print(key,[(t['completed'],t['episodes'],round(t['rate'],4))for t in q['directions'].values()],q['leg_events'])
print('std',a['std_before'],a['std_after'],'pg',r['scale']['policy'],'bound',r['scale']['clip_norm_bound'])
dest=Path(f'reports/gpu1_f200b_{n}_training.json')
dest.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
Path(f'upload/gpu1_f200b_{n}_adam.jsonl').write_text(''.join(json.dumps(v,allow_nan=False)+'\n'for v in records))
