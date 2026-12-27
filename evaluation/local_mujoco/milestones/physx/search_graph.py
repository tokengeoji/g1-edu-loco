"""Generate and check a simulation-only graph with a tunable 42-vector."""
from pathlib import Path
import json
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from export_residual import prepare, digest_file


class Search(torch.nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net

    def forward(self,mean,joint,context,coefficients):
        return self.net(mean,joint,context,coefficients=coefficients)


def export(directory,output):
    net,_,recipe,model=prepare(directory)
    cap=recipe['step']==400 and net.forecast is not None and net.projection is None
    if cap:
        assert recipe['forecast']==[.018,2.,1.5,.03,0,0.,.06,.04,0.,0.,-.04,.054,.10]
        wrapper=net.eval()
    else:
        if net.projection is None or net.forecast is not None or recipe['step']!=200:
            raise ValueError('projected 200 or roll 400 parent required')
        wrapper=Search(net).eval()
    rng=np.random.default_rng(2712272)
    count=2048
    inputs=dict(mean=rng.normal(size=(count,29)).astype('f'),
                joint=rng.uniform(-1.4,1.8,(count,29)),
                context=rng.uniform([.33,.40,0.,0.],[.91,.93,.55,9.],(count,4)))
    if cap:
        inputs['velocity']=rng.uniform(-15.,15.,(count,29))
    inputs['context'][:128,2]=0.
    tensors=tuple(torch.from_numpy(v) for v in inputs.values())
    weights=net.theta.numpy()
    output.mkdir(parents=True,exist_ok=True)
    f=output/'dynamic.onnx'
    assert not f.exists()
    torch.onnx.export(wrapper,(*[v[:1] for v in tensors],net.theta.clone()),f,opset_version=17,
        input_names=[*inputs,'coefficients'],output_names=['action'],
        dynamic_axes={k:{0:'batch'} for k in (*inputs,'action')})
    onnx.checker.check_model(str(f))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    def load(path):
        return ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
    session=load(f)
    parent=load(model/'feedback.onnx').run(None,inputs)[0]
    errors=[]
    for j in range(5):
        theta=weights.copy()
        if j:
            fields=np.r_[22,32:42] if cap else np.arange(10)
            theta[fields]+=rng.normal(0.,.035,len(fields))
        dynamic=session.run(None,dict(inputs,coefficients=theta))[0]
        expected=wrapper(*tensors,torch.from_numpy(theta)).detach().numpy()
        if j==0:
            errors.append(float(np.max(np.abs(parent-dynamic))))
        errors.append(float(np.max(np.abs(expected-dynamic))))
    if not np.isfinite(errors).all() or max(errors)>=1.e-5:
        raise ValueError(errors)
    result=dict(errors=errors,samples_per_vector=count,coefficients=5,parent=digest_file(model/'feedback.onnx'),
                base=recipe['base'],recipe=digest_file(model/'residual.json'),graph=digest_file(f))
    (output/'dynamic.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    export(Path(sys.argv[1]),Path(sys.argv[2]))
