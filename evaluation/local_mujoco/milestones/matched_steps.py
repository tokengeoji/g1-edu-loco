"""Compare ankle positions and contact loads using exactly matched downward starts."""
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from verify_ticks import require


def extract(d):
    cases = {r['id']:r for r in map(json.loads,open(d/'details.jsonl')) if r['di']=='DOWN'}
    require(len(cases)==100, 'full downward panel')
    data = {}
    with tarfile.open(d/'traces.tar','r|*') as f:
        for m in f:
            key=Path(m.name).stem
            if not m.name.endswith('.npz') or key not in cases:
                continue
            row=cases.pop(key)
            with np.load(io.BytesIO(f.extractfile(m).read()),allow_pickle=False) as z:
                r=json.loads(str(z['record']))
                c=z['contact_extra']
                p=z['pose']
                body=z['body_names'].tolist()
                geom=z['geom_names'].tolist()
                steps=[]
                for i,(tick,foot) in enumerate(zip(row['ticks'],row['seq'])):
                    if foot=='B':
                        steps.append(None)
                        continue
                    side=int(foot=='R')
                    j=body.index(('right' if side else 'left')+'_ankle_roll_link')
                    x0=1.+i*.29
                    window=round(.04*r['hz'])
                    mask=(c[:,1]==j)&(c[:,0]<=tick)&(c[:,0]>tick-window)&(c[:,4]>=.95)&(c[:,3]>0)
                    on=c[mask & (c[:,2]==geom.index(f'iic_tread_{i+1}'))]
                    require(np.unique(on[:,0]).size==window,'support window')
                    next_name=f'iic_tread_{i+2}' if i<9 else 'iic_landing'
                    next_rows=c[mask&(c[:,2]==geom.index(next_name))]
                    mean_flat_load=float(next_rows[:,10].sum()/(r['weight_n']*window))
                    steps.append(dict(foot=foot,time=tick/r['hz'],ankle_mm=1000*(p[tick-1,4+3*side]-x0),
                        torso_mm=1000*(p[tick-1,0]-x0),contact_mm=1000*(np.average(on[:,5],weights=on[:,3])-x0),
                        load=float(on[:,10].sum()/(r['weight_n']*window)),shared=bool(len(next_rows)),
                        next_load=mean_flat_load))
                data[r['index']]=dict(start=[r['dist'],r['initial_y_m'],r['seed']],safe=row['safe'],
                     complete=row['outcome']=='complete',steps=steps)
    require(not cases and len(data)==100,'missing downward run')
    (d/'matched_steps.json').write_text(json.dumps(data,allow_nan=False))
    return data


def compare(left,right):
    require(left.keys()==right.keys() and all(left[k]['start']==right[k]['start'] for k in left),'starts')
    results={}
    for name in ('complete','safe'):
        subset=[(left[k],right[k]) for k in left if left[k][name] and right[k][name]]
        records=[]
        for i in range(10):
            rows=[(a['steps'][i],b['steps'][i]) for a,b in subset if min(len(a['steps']),len(b['steps']))>i]
            rows=[(a,b) for a,b in rows if a and b]
            m=dict(step=i+1,n=len(rows),same_foot=sum(a['foot']==b['foot'] for a,b in rows))
            if rows:
                m['shared']=[sum(x[t]['shared'] for x in rows) for t in range(2)]
                for k in ('ankle_mm','torso_mm','contact_mm','time','load','next_load'):
                    z=np.array([[a[k],b[k]] for a,b in rows])
                    diff=z[:,1]-z[:,0]
                    same=np.array([a['foot']==b['foot'] for a,b in rows],dtype=bool)
                    m[k]=dict(medians=np.median(z,axis=0).tolist(),paired_median=float(np.median(diff)),
                         quartiles=np.quantile(diff,[.25,.75]).tolist(),increased=int((diff>0).sum()),
                         same_foot_delta=float(np.median(diff[same])) if same.any() else None)
            records.append(m)
        results[name]=dict(n=len(subset),steps=records)
    return results


if __name__=='__main__':
    out=Path(sys.argv[1])
    folders=list(map(Path,sys.argv[2:]))
    results={}
    for d in folders:
        if (d/'matched_steps.json').exists():
            data=json.loads((d/'matched_steps.json').read_text())
        else:
            data={str(k):v for k,v in extract(d).items()}
        if results:
            prior=next(reversed(results))
            summary=compare(results[prior],data)
            key=prior+'_'+d.name
            (out/(key+'.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
            for k,t in summary.items():
                print(key,k,t['n'],[(s['step'],round(s['ankle_mm']['paired_median'],1),s['shared']) for s in t['steps'] if s['n']],flush=True)
        results[d.name]=data
