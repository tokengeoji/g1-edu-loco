"""Paired MuJoCo replay of the six deviations at half the sampled displacement."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from averaged_update import FIRST, LAST, path, sha, load, change, summarize


STUDY=Path('approach13')
SOURCE=Path('paired/neutral/source')
DATA=Path('paired')/f'observation-{FIRST}-{LAST}.npz'


def halfway(samples):
    p=np.asarray(samples, dtype=np.float64)
    assert p.shape==(7,42) and np.isfinite(p).all()
    assert not np.ptp(p[:,:10],axis=0).any() and not np.ptp(p[:,20:],axis=0).any()
    mid=p[1:].copy()
    mid[:,10:20]=(p[0,10:20]+mid[:,10:20])*.5
    return mid


def replay(u, depth, digest):
    assert FIRST<=u<=LAST and depth.shape==(7,4)
    ck=load(path(u))
    assert digest==sha(path(u))==load(Path('physx/search/verified')/path(u).name)['sha256']
    assert ck['parent']==sha(path(u-1)) and ck['pop'][0]==load(path(u-1))['center']
    assert ck['update']==u
    assert ck['paired']['source']=={p.name:sha(p) for p in SOURCE.iterdir() if p.is_file()}
    assert (depth<.531).all(0).tolist()==(depth<.531).any(0).tolist()
    active=np.flatnonzero((depth<.531).all(0)).tolist()
    assert active in ([0],[0,2])
    starts=[dict(ck['starts'][k],index=100000+u*4+k,seed=380000+u*4+k) for k in active]
    assert all(s['direction']=='UP' for s in starts)
    return dict(update=u,starts=starts,cases=active,pop=halfway(ck['pop']).tolist(),
                checkpoint=digest,source=ck['paired']['source'])


def configs(first,last):
    assert FIRST<=first<=last<=LAST
    with np.load(DATA,allow_pickle=False) as history:
        depths=history['d'][:,1]
        digests=history['sha']
    for u in range(first,last+1):
        j=u-FIRST
        yield STUDY/'output'/f'u{u:06d}',replay(u,depths[j],str(digests[j]))


def prepare(first,last):
    for folder,cfg in configs(first,last):
        folder.mkdir(parents=True,exist_ok=False)
        (folder/'request.json').write_text(json.dumps(cfg,allow_nan=False,sort_keys=True))


def report(end=170):
    # Existing replay batch only. No starts beyond this cutoff enter the summary.
    assert FIRST <= end <= LAST
    import onnxruntime as ort
    from verify_pairs import verify

    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    graph=SOURCE/'dynamic.onnx'
    assert sha(graph)==load(SOURCE/'dynamic.json')['graph']
    session=ort.InferenceSession(str(graph),opts,providers=['CPUExecutionProvider'])
    base=load(SOURCE/'initial.json')['base']
    totals=Counter()
    trials=[]
    starts=[]
    comparisons=[]
    errors=[]
    for folder,cfg in configs(FIRST,end):
        u=cfg['update']
        assert load(folder/'request.json')==cfg
        assert load(folder/'result.json')['source']==cfg['source']
        proof=verify(folder,session,base,None)
        assert proof['verified'] and proof['episodes']==6*len(cfg['starts'])
        (folder/'verified.json').write_text(json.dumps(proof,allow_nan=False))
        errors.append(proof['max_action_error'])
        for k in ('episodes','physics_ticks','control_ticks','terrain_contact_rows'):
            totals[k]+=proof[k]
        ref=Path('paired/output')/folder.name
        ck=load(path(u))['paired']
        assert load(ref/'verified.json')['verified']
        assert sha(ref/'result.json')==ck['result'] and sha(ref/'rollouts.jsonl')==ck['records']
        prior={(v['slot'],v['case']):v for v in map(json.loads,open(ref/'rollouts.jsonl'))}
        assert len(prior)==28
        fresh={(v['slot'],v['case']):v for v in map(json.loads,open(folder/'rollouts.jsonl'))}
        for i,k in enumerate(cfg['cases']):
            focus=prior[0,k]['safe']
            vals=[]
            for slot in range(6):
                orig=prior[slot+1,k]
                new=fresh[slot,i]
                pair=change(orig,new,0,[dict(edge=0)],True)
                assert pair['direction']=='UP'
                vals.append(dict(**pair,center=focus,u=u))
                trials.append(new['record'])
            comparisons.extend(vals)
            starts.append(dict(center=focus,original=sum(x['old'] for x in vals),half=sum(x['new'] for x in vals)))
    with np.load(DATA,allow_pickle=False) as history:
        length=end-FIRST+1
        active=history['d'][:length,1,0,:]<.531
        base_ok=history['safe'][:length,1]
    assert len(starts)==active.sum() and totals['episodes']==len({r['id'] for r in trials})==len(starts)*6
    assert sum(x['original'] for x in starts)==(base_ok[:,1:] & active[:,None]).sum()
    assert sum(x['center'] for x in starts)==base_ok[:,0][active].sum()
    (STUDY/'trials.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in trials))
    by_start={}
    for key,passed in [('center_safe',True),('center_failed',False)]:
        selected=[v for v in starts if v['center']==passed]
        by_start[key]=dict(n=len(selected),original=sum(v['original']>0 for v in selected),
            half=sum(v['half']>0 for v in selected),
            both=sum(v['original']>0 and v['half']>0 for v in selected),
            more=sum(v['original']<v['half'] for v in selected),
            fewer=sum(v['original']>v['half'] for v in selected))
    out=dict(first=FIRST,last=end,verified=True,**totals,max_action_error=max(errors),
        starts=by_start,paired=summarize(comparisons),control_source=sha(DATA),
        center_safe=summarize([r for r in comparisons if r['center']]),
        center_failed=summarize([r for r in comparisons if not r['center']]),
        earlier=summarize([r for r in comparisons if r['u']<=(FIRST+end)//2]),
        later=summarize([r for r in comparisons if r['u']>(FIRST+end)//2]))
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    if len(sys.argv)==3:
        prepare(*map(int,sys.argv[1:]))
    else:
        report()
