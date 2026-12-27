"""Verify the replayed first camera/command and the earliest measured safety faults."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import io
import json
import sys
import tarfile

import numpy as np
from verify_ticks import require
from verify_series import read, sha


def first_event(z):
    q,dq,tau=np.split(z['state'],3,axis=1)
    lo,hi,l,h,v,t=z['bounds']
    names=z['joint_names'].tolist()
    flag=[]
    for k,a in (('low',q<np.maximum(lo,l)),('high',q>np.minimum(hi,h)),
                ('speed',abs(dq)>v),('torque',abs(tau)>t)):
        i,j=np.where(a)
        if len(i):
            flag.append((int(i[0])+1,k+'_'+names[j[0]]))
    c=z['contact_extra']
    bodies=z['body_names'].tolist()
    feet=[bodies.index(side+'_ankle_roll_link') for side in ('left','right')]
    x=c[~np.isin(c[:,1],feet)]
    if len(x):
        flag.append((int(x[0,0]),'contact_'+bodies[int(x[0,1])]))
    return min(flag,default=(None,None))


def examine(d,replayed):
    ids={r['id']:r for r in map(json.loads,open(d/'trials.jsonl'))}
    detail={r['id']:r for r in map(json.loads,open(d/'details.jsonl'))}
    top=read(d/'support_geometry.json')['episodes']
    require(len(ids)==200 and ids.keys()==detail.keys(),'record identities')
    events=defaultdict(Counter)
    failed=defaultdict(Counter)
    timing=defaultdict(Counter)
    depths=defaultdict(list)
    maximum=0.
    with tarfile.open(d/'traces.tar','r|*') as tar:
        for m in tar:
            if not m.name.endswith('.npz'):
                continue
            key=Path(m.name).stem
            meta=ids.pop(key)
            row=detail[key]
            rec=replayed.pop(meta['seed'])
            side=rec['di']
            require((meta['di'],meta['index'],meta['dist'])==(side,rec['index'],rec['distance']),'onset')
            buf=tar.extractfile(m).read()
            require(hashlib.sha256(buf).hexdigest()==meta['sha256'],'trace')
            with np.load(io.BytesIO(buf),allow_pickle=False) as z:
                first=z['control'][0]
                require(np.array_equal(first[:4],[0.,0.,0.,0.]),'phase')
                error=max(abs(first[7:36]-rec['target']).max(),abs(first[36:]-rec['action']).max())
                require(error<1.e-6,'action or target differs')
                maximum=max(maximum,float(error))
                t,what=first_event(z)
            valid=row['safe'] and top[key]['geometry'] and top[key]['landing'] and not top[key]['contact']
            if what:
                require(not valid,'safety fault on accepted trajectory')
                events[side][what]+=1
                passed=sum(k<t for k in row['ticks'])
                timing[side][str(passed)]+=1
            if not valid:
                if what:
                    failed[side]['body_or_joint']+=1
                elif row['safe']:
                    tag='landing' if top[key]['geometry'] else 'surface'
                    failed[side][tag]+=1
                else:
                    failed[side][row['outcome']]+=1
            depths[side].append(rec['depth'])
    require(not ids,'missing records')
    summary={}
    for side,values in depths.items():
        x=np.array(values)
        require(len(x)==100,'directions')
        summary[side]=dict(first_fault=events[side],after_support=timing[side],losses=failed[side],
            first_depth=np.percentile(x,[0,50,100]).tolist(),large_active=int(sum(x>.75)),
            large_full=int(sum(x>=.79)),first_active=int(sum(x>.775)),short_active=int(sum(x<.531)))
    return dict(onset_max_error=maximum,directions=summary)


def compare(root):
    f=root/'onset.jsonl'
    replay={v['seed']:v for v in map(json.loads,open(f))}
    require(len(replay)==1200,'unique starts')
    out={}
    for i in range(40,46):
        d=Path(f'pilots/gpu1_cap10_550_confirmation{i}')
        key=40+(i-40)*5
        out[key]=examine(d,replay)
        print(key,out[key]['onset_max_error'],out[key]['directions']['DOWN'],flush=True,file=sys.stderr)
    require(not replay,'unused starts')
    return dict(onset=sha(f),bands=out)


if __name__=='__main__':
    print(json.dumps(compare(Path(sys.argv[1])),allow_nan=False,indent=2))
