"""Check the depth-dependent branch of the saved graph using matched observations for ten coefficients."""
from pathlib import Path
import json
import sys

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from search_graph import prepare, digest_file


def check():
    folder=Path('pilots/gpu1_physxfit_100')
    net,_,recipe,model=prepare(folder)
    assert recipe['training_checkpoint']==digest_file(Path('physx/search/records/update-000100.json'))
    graph=Path('physx/search/dynamic.onnx')
    assert digest_file(graph)==digest_file(Path('paired/source/dynamic.onnx'))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(graph),opts,providers=['CPUExecutionProvider'])
    fixed=ort.InferenceSession(str(model/'feedback.onnx'),opts,providers=['CPUExecutionProvider'])
    theta=np.array(recipe['theta'])
    rng=np.random.default_rng(100271)
    n=4096
    feed=dict(mean=rng.normal(size=(n,29)).astype('f'),joint=rng.uniform(-1.2,1.2,(n,29)),
              context=rng.uniform([.31,.47,.45,0.],[.85,.8,.55,3.],(n,4)))
    ctx=feed['context']
    ctx[:512,2]=0.
    ctx[512:1536,1]=.5
    ctx[1536:2048,1]=.531
    ctx[2048:2560,0]=.65
    ctx[2560:3072,1]=.527
    inactive=(ctx[:,0]>=.65)|(ctx[:,1]>=.531)|(ctx[:,2]<=0.)
    expected=fixed.run(None,feed)[0]
    baseline=session.run(None,dict(feed,coefficients=theta))[0]
    err=float(abs(expected-baseline).max())
    assert err<1.e-5
    steps=np.array([.012,.023,.018,.026,.045,.015,.028,.017,.028,.046])*.18
    changed=[]
    largest=0.
    for i,step in enumerate(steps):
        sample=theta.copy()
        sample[10+i]+=step
        y=session.run(None,dict(feed,coefficients=sample))[0]
        with torch.no_grad():
            z=net(*[torch.from_numpy(v) for v in feed.values()],coefficients=torch.from_numpy(sample)).numpy()
        diff=float(np.abs(z-y).max())
        assert diff<1.e-5 and np.isfinite(y).all()
        largest=max(largest,diff)
        assert np.array_equal(y[inactive],baseline[inactive])
        n_diff=int(np.sum(np.any(y!=baseline,axis=1)))
        assert n_diff>0
        changed.append(n_diff)
    return dict(fixed=digest_file(model/'feedback.onnx'),dynamic=digest_file(graph),
                reference_samples=n,inactive=int(inactive.sum()),max_parent_error=err,
                max_action_error=largest,unchanged_inactive=True,changed=changed)


if __name__=='__main__':
    print(json.dumps(check(),indent=2,allow_nan=False))
