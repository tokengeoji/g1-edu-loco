"""Matched 2x2 intervention on two archived mean policies with one identical feedback law."""
from pathlib import Path
import hashlib
import json
import math
import sys
from collections import Counter

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from cap_report import compare,quality
from refinement_report import evaluation,read


def test_pair(changes):
    g,l=changes['gained'],changes['lost']
    d=g+l
    return min(1.,2*sum(math.comb(d,i) for i in range(min(g,l)+1))/2**d)


def compare_checkpoints(n):
    stem=f'gpu1_f200b_{n}'
    root=Path('pilots')
    ref='gpu1_physxfit_200'
    names={'start':ref,'actor':stem+'_actor','encoder':stem+'_encoder','both':stem}
    recipe=read(root/ref/ref/'residual.json')
    feedback=read(root/ref/ref/'feedback.json')['feedback_sha256']
    p={k:root/v for k,v in names.items()}
    cohorts={}
    endpoints={}
    for key,d in p.items():
        fixed=evaluation(d.name,ref,recipe['training_checkpoint'])
        assert fixed['policy']['feedback_sha256']==feedback
        x=read(d/d.name/'export.json')
        if key in ('start','both'):
            assert x['sha256']==fixed['policy']['base_sha256']
        else:
            assert x['checkpoint'] is None
            for file,module in [('actor.onnx','actor'),('0-depth_encoder.onnx','encoder')]:
                q=p['both' if key==module else 'start']
                y=read(q/q.name/'export.json')
                assert x['parents'][module]==y['sha256'] and x['files'][file]==y['files'][file]
                assert hashlib.sha256((d/d.name/'exported'/file).read_bytes()).hexdigest()==y['files'][file]
        rows={(r['di'],r['index']):(r['dist'],r['y']) for r in map(json.loads,(d/'details.jsonl').read_text().splitlines())}
        if cohorts:
            assert cohorts==rows
        else:
            assert len(rows)==200
            cohorts=rows
        q=quality(d)
        item=dict(pair=x.get('parents'),sha256=x['sha256'],feedback=feedback,
                  verified=fixed['verified'],quality=q,by_direction=fixed['fixed'])
        if key!='start':
            proof=read(d/'on_policy_inputs.json')
            assert proof['episodes']==200 and proof['full']<1.e-5 and proof['checkpoint']==x['sha256']
            item['parity']=proof
        if key in ('actor','encoder'):
            item['timing']=read(Path('reports')/(d.name+'_phase.json'))
            raw=read(Path('reports')/(d.name+'_load.json'))
            for side in ('UP','DOWN'):
                assert q[side]['confirmed']==item['timing'][side+'_confirmed']['episodes']
                for name,axis in raw[side]['joints'].items():
                    assert axis['active_count']==item['timing'][side]['axes'].get('demand_'+name,{}).get('episodes',0)
        endpoints[key]=item
    edges={}
    for old,new in [('start','actor'),('start','encoder'),('start','both'),('actor','both'),('encoder','both')]:
        delta=compare(p[old],p[new])
        edges[old+'_to_'+new]=delta
        for di,values in delta.items():
            values['confirmed']['paired_binomial_p']=test_pair(values['confirmed'])
    effect={}
    for side in ('UP','DOWN'):
        def confirmed(k):
            return endpoints[k]['quality'][side]['confirmed']
        actor = ((confirmed('actor')-confirmed('start'))+(confirmed('both')-confirmed('encoder')))/2
        encoder = ((confirmed('encoder')-confirmed('start'))+(confirmed('both')-confirmed('actor')))/2
        interaction=confirmed('both')-confirmed('encoder')-confirmed('actor')+confirmed('start')
        assert actor+encoder==confirmed('both')-confirmed('start')
        effect[side]=dict(actor=actor,encoder=encoder,interaction=interaction)
    return dict(B=n,conditions=endpoints,pairs=edges,effects_pp=effect)


if __name__=='__main__':
    n=int(sys.argv[1])
    data=compare_checkpoints(n)
    for name,entry in data['conditions'].items():
        print(name,[(d['counts'][1:],entry['quality'][s]['confirmed'])for s,d in entry['by_direction'].items()])
    print(data['effects_pp'])
    Path(f'reports/gpu1_f200b_{n}_cross.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
