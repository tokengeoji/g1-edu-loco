"""Replay the averaged parameter update on its own starts and on the next starts in MuJoCo."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
from inactive_scores import read as load, digest as sha

STUDY=Path('approach12')
FIRST=151
LAST=200


def path(u):
    return Path('physx/search/records')/f'update-{u:06d}.json'


def config(u):
    r=load(path(u))
    before=load(path(u-1))
    assert r['parent']==sha(path(u-1)) and r['pop'][0]==before['center']
    assert r['update']==u and r['paired']['source']=={p.name:sha(p) for p in Path('paired/neutral/source').iterdir() if p.is_file()}
    selected=[r['center']]
    if u>FIRST:
        selected.append(before['pop'][0])
    return dict(update=u,starts=r['starts'],pop=selected,source=r['paired']['source'],checkpoint=sha(path(u)))


def prepare(first,last):
    assert FIRST<=first<=last<=LAST
    for u in range(first,last+1):
        folder=STUDY/'output'/f'u{u:06d}'
        folder.mkdir(parents=True,exist_ok=False)
        p=folder/'request.json'
        p.write_text(json.dumps(config(u),allow_nan=False,sort_keys=True))


def summarize(rows):
    a=Counter()
    for r in rows:
        a['n']+=1
        a['before']+=r['old']
        a['after']+=r['new']
        a['gain']+=not r['old'] and r['new']
        a['loss']+=r['old'] and not r['new']
        a['ties']+=r['delta']==0
    a['mean_change']=float(np.mean([r['delta'] for r in rows])) if rows else None
    return a


def change(before, after, index, leads, active):
    """For a replay on the next draw, the old center is the replay slot."""
    for field in ('di','dist','initial_y_m','index','seed','speed'):
        assert before['record'][field]==after['record'][field]
    assert index in (0,1) and len(leads)>index
    if index==1:
        before,after=after,before
    if not active:
        assert before['safe']==after['safe'] and before['score']==after['score']
    return dict(group='next' if index else 'same',direction=after['record']['di'],
        lead=leads[-1-index]['edge'],old=before['safe'],new=after['safe'],
        active=bool(active),delta=after['score']-before['score'])


def report():
    import onnxruntime as ort
    from verify_pairs import verify

    src=Path('paired/neutral/source')
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    graph=src/'dynamic.onnx'
    assert sha(graph)==load(src/'dynamic.json')['graph']
    session=ort.InferenceSession(str(graph),opts,providers=['CPUExecutionProvider'])
    base=load(src/'initial.json')['base']
    totals=Counter()
    changes=[]
    details=[]
    peak=0.
    records=[]
    obs=Path('paired')/f'observation-{FIRST}-{LAST}.npz'
    with np.load(obs,allow_pickle=False) as captured:
        depth=captured['d'][:,1]
        hashes=captured['sha']
    assert depth.shape==(LAST-FIRST+1,7,4)
    assert np.all((depth>=.531)==(depth[:,:1]>=.531))
    for u in range(FIRST,LAST+1):
        assert hashes[u-FIRST]==sha(path(u))
        d=STUDY/'output'/f'u{u:06d}'
        assert load(d/'request.json')==config(u)
        ck=load(path(u))
        assert sha(path(u))==load(Path('physx/search/verified')/path(u).name)['sha256']
        assert load(d/'result.json')['source']==ck['paired']['source']
        proof=verify(d,session,base,None)
        assert proof['verified'] and proof['episodes']==(4 if u==FIRST else 8)
        peak=max(peak,proof['max_action_error'])
        (d/'verified.json').write_text(json.dumps(proof,allow_nan=False))
        for k in ('episodes','physics_ticks','control_ticks','terrain_contact_rows'):
            totals[k]+=proof[k]
        ref=Path('paired/output')/d.name
        assert load(ref/'verified.json')['verified'] and sha(ref/'result.json')==ck['paired']['result']
        assert sha(ref/'rollouts.jsonl')==ck['paired']['records']
        prior={r['case']:r for r in map(json.loads,open(ref/'rollouts.jsonl')) if r['slot']==0}
        assert len(prior)==4
        gain=float(ck['objectives'][0]-max(ck['objectives'][1:]))
        changes.append(dict(edge=gain,change=float(np.linalg.norm(np.array(ck['center'])-ck['pop'][0]))))
        for v in map(json.loads,open(d/'rollouts.jsonl')):
            j=v['case']
            assert v['slot'] in (0,1)
            details.append(change(prior[j],v,v['slot'],changes,depth[u-FIRST,0,j]<.531))
            records.append(v['record'])
    expected=4*(LAST-FIRST+1)+4*(LAST-FIRST)
    assert totals['episodes']==len({r['id'] for r in records})==expected
    (STUDY/'trials.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records))
    result=dict(first=FIRST,last=LAST,verified=True,**totals,max_action_error=peak,
        parent_best=sum(v['edge']>0 for v in changes),no_score_difference=sum(v['edge']==0 for v in changes),
        total_movement=sum(v['change'] for v in changes),
        movement_when_parent_best=sum(v['change'] for v in changes if v['edge']>0))
    for tag in ('same','next'):
        result[tag]={}
        for di in ('UP','DOWN'):
            rows=[v for v in details if v['group']==tag and v['direction']==di]
            assert len(rows)==(100 if tag=='same' else 98)
            result[tag][di]=dict(all=summarize(rows),
                active=summarize([v for v in rows if v['active']]),
                parent_best=summarize([v for v in rows if v['lead']>0]),
                active_parent_best=summarize([v for v in rows if v['active'] and v['lead']>0]),
                active_other_best=summarize([v for v in rows if v['active'] and v['lead']<0]),
                other_best=summarize([v for v in rows if v['lead']<0]))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    if len(sys.argv)==3:
        prepare(*map(int,sys.argv[1:]))
    else:
        report()
