"""Compare one-at-a-time perturbations with both directions of the original 200-run panel."""
from pathlib import Path
import json
import sys
from math import comb

from cap_report import compare
from check_confirmation import verify_panel
from pitch_sensitivity import parameters
from verify_series import read, sha
from verify_ticks import require


def sign_test(gained,lost):
    n=gained+lost
    if not n:
        return 1.
    return min(1.,sum(comb(n,j) for j in range(min(gained,lost)+1))*2./2**n)


def run():
    parent=Path('pilots/gpu1_cap10_600')
    initial=read(parent/parent.name/'residual.json')
    options=parameters(initial['theta'])
    study=read(Path('approach11/comparison.json'))
    require(initial['training_checkpoint']==study['checkpoint'],'same ancestry')
    out={}
    for slot,name in enumerate(('base','plus','minus')):
        path=parent if slot==0 else parent.with_name(f'gpu1_flex_{name}_600')
        model=path/path.name
        recipe=read(model/'residual.json')
        info=read(model/'feedback.json')
        require(recipe['theta']==options[slot].tolist() and recipe['forecast']==initial['forecast'],'arm')
        for k,v in initial.items():
            if k!='theta':
                require(recipe[k]==v,'single change')
        require(sha(model/'residual.json')==info['recipe_sha256'] and
                sha(model/'feedback.onnx')==info['feedback_sha256'],'export')
        require(sha(path/'source/matrix_50.json')==sha(parent/'source/matrix_50.json'),'fixed panel')
        stats=verify_panel(path,info['feedback_sha256'],parent)
        if slot:
            require(recipe['source_policy_sha256']==sha(parent/parent.name/'residual.json'),'parent')
        changes=compare(parent,path)
        if slot:
            require(changes==read(path/'compared.json'),'compared starts')
        rows=list(map(json.loads,open(path/'details.jsonl')))
        trials=list(map(json.loads,open(path/'trials.jsonl')))
        require(len(trials)==200 and all(r['pt']==info['recipe_sha256'] and r['speed']==.5 and
                r['feedback_error']<1.e-5 for r in trials),'policy and speed')
        part={}
        for di in ('UP','DOWN'):
            v=changes[di]['confirmed']
            require(v['gained']+v['both']==stats[di]['confirmed'],'paired direction')
            cases=[r for r in rows if r['di']==di]
            part[di]=dict(confirmed_sign_test=sign_test(v['gained'],v['lost']),
                ankle_pitch=sum(any('ankle_pitch' in k for k in r['axis']['edu']) for r in cases),
                nonfoot=sum(bool(r['contacts']) for r in cases),
                treads=[sum(r['level']>=i for r in cases) for i in range(1,11)])
        out[name]=dict(check=stats,paired=changes,diagnostics=part,theta20=recipe['theta'][20],
                       max_output_error=max(r['feedback_error'] for r in trials))
    return dict(parent=study['checkpoint'],fixed=out)


if __name__=='__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
