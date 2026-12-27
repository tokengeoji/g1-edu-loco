"""Audit the paired knee/ankle perturbations before considering further training."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from pitch_sensitivity import OPTIONS, samples, parameters
from strict import episode
from support_geometry import validate
from verify_series import read, sha
from verify_ticks import audit, require


def counts(rows,base):
    require(len(rows)==len(base)>0,'pair count')
    hist=Counter()
    for r,p in zip(rows,base):
        v,w=r['record'],p['record']
        require(all(v[k]==w[k] for k in ('seed','dist','initial_y_m','speed','di','index')),'same start')
        hist['n']+=1
        hist['ordinary']+=v['outcome']=='complete'
        hist['safe']+=r['safe']
        hist['confirmed']+=r['finish_bonus']
        hist['gained']+=r['finish_bonus'] and not p['finish_bonus']
        hist['lost']+=p['finish_bonus'] and not r['finish_bonus']
        hist['pitch']+=any('ankle_pitch' in k for k in r['summary']['axis']['edu'])
        hist['contact']+=bool(r['summary']['contacts'])
    return hist


def analyze(d):
    params=read(d/'params.json')
    parent=d/'source/base600.json'
    state=read(parent)
    require(state['update']==600 and sha(parent)==params['parent']==sha(Path('refine/records')/'update-000600.json'),
            'parent identity')
    require(all(sha(d/'source'/k)==v for k,v in state['sources'].items()),'source parity')
    require(params['starts']==samples() and params['options']==list(map(list,OPTIONS)),'perturbations')
    np.testing.assert_array_equal(params['coefficients'],parameters(state['center']))
    data=list(map(json.loads,open(d/'rollouts.jsonl')))
    starts=params['starts']
    n=len(starts)
    require(n==36 and len(data)==n*len(OPTIONS) and len(set(v['seed'] for v in starts))==n,'design')
    raw=d/'rollouts.tar'
    tickfile=d/'trials.jsonl'
    with tickfile.open('w') as f:
        for k,r in enumerate(data):
            slot,j=divmod(k,n)
            a=starts[j]
            rec=dict(r['record'])
            require(slot==r['slot'] and rec['id'].startswith(f'u000001p{slot:02d}_') and
                    rec['pt']==state['base'] and rec['di']=='DOWN' and rec['speed']==a['speed'] and
                    rec['seed']==a['seed'] and rec['dist']==a['dist_to_first_step_m'] and
                    rec['index']==a['index'] and rec['initial_y_m']==a['initial_y_m'],'start')
            require(rec.pop('training_graph')==state['sources']['dynamic.onnx'] and
                    0<=rec.pop('feedback_error')<1.e-5 and 0<=rec.pop('corrected')<=rec['frames'],'ONNX')
            print(json.dumps(rec,allow_nan=False),file=f)
    proof=audit(raw,tickfile)
    require(proof['verified'] and proof['episodes']==len(data),'verified NPZ')
    geo={}
    with tarfile.open(raw) as tar,(d/'details.jsonl').open('w') as f:
        for name in ('params.json','rollouts.jsonl'):
            require(tar.extractfile('u000001/'+name).read()==(d/name).read_bytes(),'archive records')
        for r in data:
            a=r['record']
            buf=tar.extractfile('u000001/'+a['id']+'.npz').read()
            require(hashlib.sha256(buf).hexdigest()==a['sha256'],'raw')
            with np.load(io.BytesIO(buf),allow_pickle=False) as z:
                detail=episode(z,a)
                safe=detail['safe'] and detail['vertical_support'] is True
                g=validate(z) if safe else None
            require(r['summary']==detail and r['safe']==safe and r['top_check']==g,'safety')
            require(r['finish_bonus']==bool(g and g['level']==10 and g['landing'] and not g['contact']),'finish')
            if g:
                geo[a['id']]=g
            print(json.dumps(detail,allow_nan=False),file=f)
    (d/'support_geometry.json').write_text(json.dumps(dict(episodes=geo),allow_nan=False))
    (d/'verified.json').write_text(json.dumps(proof,allow_nan=False))
    result=dict(checkpoint=sha(parent),raw=sha(raw),verified=proof,
                peak_error=max(r['record']['feedback_error'] for r in data),conditions=[])
    for j,(index,delta) in enumerate(OPTIONS):
        current=data[j*n:(j+1)*n]
        def selected(predicate):
            mask=[k for k,r in enumerate(starts) if predicate(r)]
            return counts([current[k] for k in mask],[data[k] for k in mask])
        result['conditions'].append(dict(index=index,delta=delta,all=counts(current,data[:n]),
            by_speed={str(v):selected(lambda x:x['speed']==v) for v in (.45,.5,.55)},
            by_distance={str(k):selected(lambda x:k/100<=x['dist_to_first_step_m']<(k+5)/100)
                         for k in range(40,70,5)}))
    return result


if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1])),allow_nan=False,indent=2))
