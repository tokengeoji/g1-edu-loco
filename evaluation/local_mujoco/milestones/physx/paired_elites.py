"""Measure which paired training outcomes can distinguish the tested feedback parameters."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def elites(up,down):
    score=up.mean(1)+.22*up.min(1)+.20*down.mean(1)
    return np.argsort(-score,kind='stable')[:3],score


def contrasts(safe_a,safe_b,score_a,score_b):
    pair=safe_a.astype(int)&safe_b.astype(int)
    spread=lambda x:(np.ptp(np.asarray(x,dtype=float),axis=0)>1.e-10)
    agree=(safe_a==safe_b)
    opposite=(safe_a[1:]!=safe_a[0])&(safe_b[1:]!=safe_b[0])&~agree[1:]
    return dict(starts=safe_a.shape[1],sampled=safe_a.size,
                exact=int((np.ptp(np.asarray(score_b,float),axis=0)==0).sum()),
                varying_a=int(spread(safe_a).sum()),varying_b=int(spread(safe_b).sum()),
                varying_both=int((spread(safe_a)&spread(safe_b)).sum()),
                varying_joint=int(spread(pair).sum()),joint=int(pair.sum()),
                safe_a=int(safe_a.sum()),safe_b=int(safe_b.sum()),
                disagree=int((~agree).sum()),flips=int(opposite.sum()),
                score_a=int(spread(score_a).sum()),score_b=int(spread(score_b).sum()))

def validated(n,prev):
    root=Path('physx/search/records')
    p=root/f'update-{n:06}.json'
    m=read(p)
    assert m['parent']==prev and m['update']==n
    pair=Path('paired/output')/f'u{n:06}'
    for field,path in [('records','rollouts.jsonl'),('request','request.json'),('result','result.json')]:
        assert sha(pair/path)==m['paired'][field]
    request=read(pair/'request.json')
    assert request['pop']==m['pop'] and request['starts']==m['starts'] and request['parent']==prev
    b=read(pair/'result.json')
    assert b['safe']==m['paired']['safe'] and b['episodes']==28
    wanted=set((k,j)for k in range(7) for j in range(4))
    for row in map(json.loads,(pair/'rollouts.jsonl').read_text().splitlines()):
        k,j=row['slot'],row['case']
        wanted.remove((k,j))
        assert b['safe'][k][j]==row['safe'] and b['score'][k][j]==row['score']
        c=m['starts'][j]
        assert row['summary']['di']==c['direction']
        assert row['summary']['dist']==c['dist'] and row['summary']['y']==c['y']
    assert not wanted
    files=list(Path('physx').glob(f'fit*/u{n:06}'))
    assert len(files)==1
    d=files[0]
    for f,h in m['verified'].items():
        assert sha(d/f)==h
    wanted=set((k,j)for k in range(7) for j in range(4))
    for half in range(2):
        folder=d/f'pair{half}'
        meta=read(folder/'meta.json')
        assert meta['population']==m['pop'] and meta['starts']==m['starts'][2*half:2*half+2]
        for k,row in enumerate(read(folder/'verified.json')['episodes']):
            a,j=meta['assignment'][k],half*2+k%2
            wanted.remove((a,j))
            assert m['safe'][a][j]==row['safe'] and row['id']==meta['indices'][k]
    assert not wanted
    return m,b,sha(p)

def measure():
    prev=sha(Path('physx/search/records/update-000050.json'))
    out={'before':prev}
    for first,last in [(51,100),(101,150),(151,200)]:
        values=[]
        for n in range(first,last+1):
            m,b,prev=validated(n,prev)
            a=np.array(m['scores'])
            j=np.array(b['score'])
            active=np.arange(10) if n<=100 else np.arange(10,20)
            pop=np.array(m['pop'])
            assert np.array_equal(np.where(np.ptp(pop,axis=0)>0)[0],active)
            x=np.array(m['safe'])
            y=np.array(b['safe'])
            adjusted=a.copy()
            inactive=np.zeros(4,bool)
            if n>150:
                dt=np.array(m['selection_first_depth'])
                inactive=(dt>=.531).all(0)
                adjusted[:,inactive]=a[:,inactive].mean(0)
            common=np.minimum(adjusted,j)
            up,down=common[:,::2],common[:,1::2]
            both,objective=elites(up,down)
            np.testing.assert_allclose(objective,m['objectives'],rtol=0,atol=1.e-12)
            center=.55*pop[0]+.45*np.average(pop[both],axis=0,weights=[.5,.3,.2])
            np.testing.assert_allclose(center,m['center'],atol=1.e-12,rtol=0)
            no_down,_=elites(up,np.zeros_like(down))
            no_up,_=elites(np.zeros_like(up),down)
            data=dict(removed_down=int(not np.array_equal(both,no_down)),
                      removed_up=int(not np.array_equal(both,no_up)),
                      changed_members=int(set(both)!=set(no_down)),down_spread=float(np.ptp(.20*down.mean(1))),
                      orig_physx_down_spread=float(np.ptp(.20*a[:,1::2].mean(1))),
                      up_spread=float(np.ptp(up.mean(1)+.22*up.min(1))))
            for key,start in [('up',0),('down',1)]:
                group=contrasts(x[:,start::2],y[:,start::2],a[:,start::2],j[:,start::2])
                group['selection_score_diff']=int((np.ptp(common[:,start::2],axis=0)>1.e-10).sum())
                if n>150:
                    group['inactive_starts']=int(inactive[start::2].sum())
                data[key]=group
            values.append(data)
        s={k:sum(row[k]for row in values)for k in values[0] if k not in ('up','down')}
        for d in ('up','down'):
            s[d]={k:sum(row[d][k]for row in values)for k in values[0][d]}
        s['end']=prev
        out[str(last)]=s
        print(last,{k:v for k,v in s.items() if k not in ('up','down','end')},s['down'])
    return out


if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(measure(),indent=2,allow_nan=False)+'\n')
