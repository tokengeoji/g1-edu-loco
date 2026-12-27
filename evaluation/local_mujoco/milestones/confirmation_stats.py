"""Analyze unseen starts independently from fixed comparison and training episodes."""
from collections import Counter
from math import sqrt
import json
from pathlib import Path
import sys
from verify_ticks import require
from verify_series import read,sha


def wilson(k,n):
    require(0<=k<=n and n>0, 'counts')
    z=1.959963984540054
    p=k/n
    radius=z*sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [(p+z*z/(2*n)+sign*radius)/(1+z*z/n) for sign in (-1,1)]


def aggregate(path,policy,walks):
    result=read(path)
    panels=result['series']['fresh']['panels']
    check=read(walks)
    graph=result['series']['fixed'][-1]['feedback']
    episodes=[]
    holdout={}
    seen=set()
    for label,digest in panels.items():
        group=policy.with_name(policy.name+'_'+label)
        require(sha(group/group.name/'feedback.onnx')==graph,'graph')
        require(sha(group/'source/matrix_50.json')==digest,'panel digest')
        r=result['evaluations'][label]
        holdout[label]={}
        rows=list(map(json.loads,open(group/'details.jsonl')))
        g=read(group/'support_geometry.json')['episodes']
        require(len(rows)==200,'panel size')
        for side in ('UP','DOWN'):
            subset=[a for a in rows if a['di']==side]
            normal=sum(a['outcome']=='complete' for a in subset)
            safe=sum(a['safe'] for a in subset)
            require(len(subset)==100 and r['evaluation'][side]['counts']==[100,normal,safe],'fixed graph outcome')
            z=check[group.name][side]
            require(z['safe']==safe,'face counts')
            holdout[label][side]=dict(n=len(subset),complete=normal,safe=safe,
                signed=z['verified_on_horizontal_faces'],replayed=z['short'],exact=z['exact_geometry'])
        for a in rows:
            key=a['dist'],a['y']
            require(key not in seen and .40<=key[0]<=.70 and abs(key[1])<=.10,'new location')
            seen.add(key)
            rec=g.get(a['id'])
            require((rec is not None)==a['safe'],'geometry audit')
            a['exact']=bool(rec and rec['geometry'] and rec['landing'] and not rec['contact'])
            episodes.append(a)

    def counts(rows):
        return [len(rows),sum(a['outcome']=='complete' for a in rows),sum(a['safe'] for a in rows),
                sum(a['exact'] for a in rows)]

    groups={}
    for side in ('UP','DOWN'):
        s=[a for a in episodes if a['di']==side]
        groups[side]=g={}
        n,normal,safe,exact=counts(s)
        g.update(n=n,complete=normal,safe=safe,exact=exact,wilson95=wilson(safe,n),
                 signed=sum(x[side]['signed'] for x in holdout.values()),
                 replayed=sum(x[side]['replayed'] for x in holdout.values()))
        limits=[.4,.45,.5,.55,.6,.65,.7000000001]
        g['approach']=[counts([a for a in s if lo<=a['dist']<hi]) for lo,hi in zip(limits,limits[1:])]
        g['first']={k:counts([a for a in s if (a['seq'][:1] or 'none')==k]) for k in ('L','R','B','none')}
        g['lateral']=[counts([a for a in s if (a['y']>=0)==b]) for b in (False,True)]
        g['outcomes']=Counter(a['outcome'] for a in s)
        g['steps']=[sum(a['level']>=k for a in s) for k in range(1,11)]
        g['contacts']=Counter(body for a in s for body in a['contacts'])
        g['axes']={k:Counter(j for a in s for j in a['axis'][k])
                   for k in ('urdf','edu','velocity','torque','raw_target')}
        g['ticks']=sum(a['physics_ticks'] for a in s)
        g['vx']=sum(a['vx'] for a in s)/len(s)
        g['unsupported_later']=sum(bool(a['skip']) for a in s)
        require(sum(r[0] for r in g['approach'])==sum(r[0] for r in g['first'].values())==n,'stratification')
    return dict(graph=graph,panels=holdout,groups=groups)


if __name__=='__main__':
    out=aggregate(*map(Path,sys.argv[1:4]))
    Path(sys.argv[4]).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for side,g in out['groups'].items():
        print(side,{k:g[k] for k in ('n','complete','safe','signed','exact','replayed','wilson95','ticks')})
        print(g['steps'],g['approach'],g['first'],g['lateral'])
