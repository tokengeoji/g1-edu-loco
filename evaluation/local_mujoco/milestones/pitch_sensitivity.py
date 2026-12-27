"""One-at-a-time downward sensitivity check with the same fixed actor, residual and geometry."""
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

# Offsets are joint target radians, separate from the observed state and hardware limits.
OPTIONS=((None,0.),(20,.015),(20,-.015),(24,.005),(24,-.005),(25,.005),(25,-.005))


def samples():
    rng=np.random.default_rng(271226589)
    result=[]
    for band in range(40,70,5):
        for speed in (.50,.50,.50,.50,.45,.55):
            result.append(dict(direction='DOWN',index=64000+len(result),
                seed=int(rng.integers(1,2**30)),dist_to_first_step_m=float(rng.uniform(band/100,(band+5)/100)),
                initial_y_m=float(rng.uniform(-.1,.1)),initial_yaw_deg=0.,speed=speed))
    return result


def parameters(seed):
    center=np.tile(seed,(len(OPTIONS),1))
    assert center.shape==(7,42)
    for slot,(axis,delta) in enumerate(OPTIONS):
        if axis is not None:
            center[slot,axis]+=delta
    return center


def run(workers):
    from refine import evaluate
    path=Path('source/base600.json')
    state=json.loads(path.read_text())
    assert state['update']==600
    assert all(hashlib.sha256((Path('source')/k).read_bytes()).hexdigest()==v for k,v in state['sources'].items())
    starts=samples()
    actions=parameters(state['center'])
    meta=dict(parent=hashlib.sha256(path.read_bytes()).hexdigest(),starts=starts,options=OPTIONS,
              coefficients=actions.tolist())
    folder=Path('output/u000001')
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'params.json').write_text(json.dumps(meta,allow_nan=False))
    jobs=[(1,j,theta,ep,True,True) for j,theta in enumerate(actions) for ep in starts]
    with mp.get_context('fork').Pool(workers) as pool,(folder/'rollouts.jsonl').open('x') as dest:
        passed=0
        for i,row in enumerate(pool.imap(evaluate,jobs),1):
            dest.write(json.dumps(row,allow_nan=False)+'\n')
            dest.flush()
            passed+=row['finish_bonus']
            if i%len(starts)==0:
                print(row['slot'],i,passed,flush=True)
                passed=0


def prepare_fixed(slot):
    """Copy the parameter-only test into the standard fixed evaluation layout."""
    import shutil
    if slot not in (1,2):
        raise ValueError('two flexion feedback probes')
    base=Path('pilots/gpu1_cap10_600')
    name='gpu1_flex_'+('plus' if slot==1 else 'minus')+'_600'
    dest=base.with_name(name)
    record=Path('refine/records/update-000600.json')
    read=lambda p: json.loads(p.read_bytes())
    digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    model=base/base.name
    policy=read(model/'residual.json')
    training=read(record)
    assert digest(record)==policy['training_checkpoint']==read(Path('approach11/comparison.json'))['checkpoint']
    assert (base/'ready').is_file() and read(base/'verified.json')['verified']
    assert policy['theta']==training['center']
    assert digest(model/'feedback.onnx')==read(model/'feedback.json')['feedback_sha256']
    assert digest(model/'residual.json')==read(model/'feedback.json')['recipe_sha256']
    theta=parameters(training['center'])[slot].tolist()
    assert theta==read(Path('approach11/params.json'))['coefficients'][slot]
    assert [i for i,(a,b) in enumerate(zip(policy['theta'],theta)) if a!=b]==[20]
    dest.mkdir(exist_ok=False)
    for folder in ('source','after1'):
        shutil.copytree(base/folder,dest/folder)
    root=dest/name
    shutil.copytree(model,root,ignore=shutil.ignore_patterns('feedback.onnx','feedback.json'))
    cfg=dict(policy,theta=theta,source_policy_sha256=digest(model/'residual.json'),
             flex_delta=OPTIONS[slot][1])
    f=root/'residual.json'
    f.write_text(json.dumps(cfg,sort_keys=True))
    meta=read(model/'meta.json')
    meta.update(model_name=name,pt_sha256=digest(f))
    (root/'meta.json').write_text(json.dumps(meta,sort_keys=True))
    print(dest,digest(f))


if __name__=='__main__':
    if sys.argv[1]=='--fixed':
        prepare_fixed(int(sys.argv[2]))
    else:
        run(int(sys.argv[1]))
