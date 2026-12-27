"""Audit the original fixed and fresh runs. Never promote a later successful extension."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from confirmation import aggregate
from confirmation_stats import wilson
from verify_series import check_series, read, sha
from verify_ticks import require


def verify_panel(folder, graph, base):
    model=folder/folder.name
    require(sha(model/'feedback.onnx')==graph, 'policy mismatch')
    for name in ('exported/actor.onnx','exported/0-depth_encoder.onnx','params/env.yaml'):
        require(sha(model/name)==sha(base/base.name/name), 'backbone or configuration')
    for name in ('source/raw_eval.py','source/residual.py','source/protect.py','after1/hardware.json'):
        require(sha(folder/name)==sha(base/name), 'protocol or hardware')
    verified=read(folder/'verified.json')
    require(verified['verified'] and verified['episodes']==200, 'raw verification')
    g=read(folder/'support_geometry.json')['episodes']
    h=read(folder/'vertical_faces.json')['episodes']
    rows=list(map(json.loads,open(folder/'details.jsonl')))
    require(len(rows)==len({r['id'] for r in rows})==200 and
            {r['id'] for r in rows if r['safe']}==g.keys()==h.keys(), 'same safe subset')
    result=dict(feedback=graph,ticks=verified['physics_ticks'],decisions=verified['control_ticks'])
    for side in ('UP','DOWN'):
        a=[r for r in rows if r['di']==side]
        ids={r['id'] for r in a if r['safe']}
        face={i for i in ids if h[i]['ok']}
        top={i for i in ids if g[i]['geometry'] and g[i]['landing'] and not g[i]['contact']}
        require(len(a)==100 and len(top)==read(folder/'support_geometry.json')['aggregate'][side]['confirmed'],
                'direction and count')
        for i in top:
            r=g[i]
            require(r['level']==10 and len(r['foot'])==10 and r['minimum_force']>=.35
                    and r['minimum_up']>=.8 and r['distance']>=1.,'top support and walk')
        result[side]=dict(n=len(a),complete=sum(r['outcome']=='complete' for r in a),safe=len(ids),
                          confirmed=len(top),horizontal=len(face),both=len(top & face))
    return result


def evaluate(n):
    root=Path('.')
    base=root/'pilots'/f'gpu1_cap10_{n}'
    proof=read(root/'refine/cap'/f'fresh{n}.json')
    series,_=check_series(root,n,variant='cap10')
    require(series['fixed']==proof['fixed'] and proof['three_geometry'] and series['three_geometry'],
            'consecutive registered scores')
    graph=series['fixed'][-1]['feedback']
    result=dict(policy=graph,base=read(base/base.name/'feedback.json')['base_sha256'],
                prior=proof['fresh'],fixed={},independent={},totals={})
    for r in series['fixed']:
        folder=base.with_name(f"gpu1_cap10_{r['update']}")
        result['fixed'][str(r['update'])]=verify_panel(folder,r['feedback'],base)
    for key,h in proof['fresh']['panels'].items():
        folder=base.with_name(base.name+'_'+key)
        with redirect_stdout(sys.stderr):
            aggregate(folder,base,h,.50)
        result['independent'][key]=verify_panel(folder,graph,base)
    require(len(result['independent'])==3,'three reserved sets')
    for side in ('UP','DOWN'):
        a=[r[side] for r in result['independent'].values()]
        out={field:sum(r[field] for r in a) for field in a[0]}
        out['wilson95']={k:wilson(out[k],out['n']) for k in ('safe','confirmed','both')}
        result['totals'][side]=out
    rows=[r[s] for stage in ('fixed','independent') for r in result[stage].values() for s in ('UP','DOWN')]
    result['minimum_of_six']={k:min(x[k] for x in rows) for k in ('safe','confirmed','both')}
    return result


if __name__=='__main__':
    print(json.dumps(evaluate(int(sys.argv[1])),indent=2,allow_nan=False))
