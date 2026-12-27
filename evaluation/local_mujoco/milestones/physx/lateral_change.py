"""Measure paired changes in transverse torso travel at fixed controller times."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

from phase_gap import read, sha, stream, intervals


def records(n, engine):
    model = f'gpu1_physxfit_{n}'
    folder = Path('pilots') / model
    assert sha(folder/'source/matrix_50.json') == sha(Path('source/matrix_50.json'))
    starts = {r['index']:r for r in read(Path('source/matrix_50.json'))['episodes'] if r['direction']=='UP'}
    source = {r['index']:r for r in map(json.loads,open(folder/'trials.jsonl')) if r['di']=='UP'}
    details = {r['index']:r for r in map(json.loads,open(folder/'details.jsonl')) if r['di']=='UP'}
    assert len(starts)==100 and starts.keys()==source.keys()==details.keys()
    assert read(folder/'verified.json')['verified']
    graph = sha(folder/model/'feedback.onnx')
    output = {}

    def append(i, result, y, reason):
        assert i not in output and np.isfinite(y).all()
        delta = y.astype(float)-starts[i]['initial_y_m']
        output[i] = dict(first=result['seq'][:1] or '-',safe=result['safe'],outcome=reason,
                         dy_cm={s:100*delta[s*200-1] for s in range(2,7) if len(delta)>=s*200})

    if engine=='mujoco':
        for i,r in details.items():
            assert r['y']==starts[i]['initial_y_m'] and r['dist']==starts[i]['dist_to_first_step_m']
            assert source[i]['hz']==200 and source[i]['speed']==.5
            with np.load(Path('paired/analysis')/model/f'{i:03d}.npz',allow_pickle=False) as z:
                assert str(z['sha'])==source[i]['sha256']
                y=z['pose'][:,1]
                assert len(y)==source[i]['steps']
                # The terminating MuJoCo guard tick has joint data, but no torso measurement.
                if r['outcome']=='guard':
                    assert np.isnan(y[-1])
                    y=y[:-1]
                append(i,r,y,r['outcome'])
    else:
        assert engine=='physx'
        paths = sorted(Path('physx').glob(f'checkf{n}_[0-9]*'))
        for i,r,meta,j,_,raw,graphs in stream(paths):
            assert graphs['feedback.onnx']==graph
            assert all(graphs[k]==sha(folder/model/k) for k in ('exported/actor.onnx','exported/0-depth_encoder.onnx'))
            lane=meta['lanes'][j]
            assert abs(meta['root'][j][1]-lane-starts[i]['initial_y_m'])<1.e-5
            assert abs(meta['root'][j][0]-1.+starts[i]['dist_to_first_step_m'])<1.e-5
            append(i,r,raw['torso_pose'][:r['ticks'],j,1].astype(float)-lane,r['reason'])
    assert output.keys()==starts.keys()
    return output


def paired(a,b):
    result={}
    for foot in ('L','R','B','-'):
        starts=[i for i in a if a[i]['first']==foot]
        if not starts:
            continue
        chosen=[i for i in starts if b[i]['first']==foot]
        row=dict(initial=len(starts),both_first=len(chosen),next_first=Counter(b[i]['first'] for i in starts),
                 old_safe=sum(a[i]['safe'] for i in chosen),new_safe=sum(b[i]['safe'] for i in chosen),
                 gained=sum(not a[i]['safe'] and b[i]['safe'] for i in chosen),
                 lost=sum(a[i]['safe'] and not b[i]['safe'] for i in chosen),
                 new_outcomes=Counter(b[i]['outcome'] for i in chosen),dy_cm={})
        for s in range(2,7):
            pairs=[(a[i]['dy_cm'][s],b[i]['dy_cm'][s]) for i in chosen
                   if s in a[i]['dy_cm'] and s in b[i]['dy_cm']]
            if pairs:
                x,y=np.asarray(pairs).T
                row['dy_cm'][s]=dict(n=len(x),before=intervals(x),after=intervals(y),change=intervals(y-x))
        result[foot]=row
    return result


if __name__=='__main__':
    a,b=map(int,sys.argv[1:])
    assert b>a>0 and a%50==b%50==0
    out=dict(before=a,after=b,quantiles=[10,50,90],seconds_from_reset=True)
    for e in ('mujoco','physx'):
        out[e]=paired(records(a,e),records(b,e))
    print(json.dumps(out,allow_nan=False,indent=2))
