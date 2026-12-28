"""Export the optional 42-coefficient policy feedback and compare with the simulator."""
import hashlib
import json
from pathlib import Path
import sys
import re
import yaml

import numpy as np
import onnx
import onnxruntime as ort
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from residual import adjust


class Feedback(torch.nn.Module):
    """One shared feedback law. All inputs are in actor order, before target mapping."""
    def __init__(self,theta,scale,projection=None,forecast=None):
        super().__init__()
        self.has_roll_cap=forecast is not None and len(forecast)==13
        self.register_buffer('forecast',None if forecast is None else torch.as_tensor(forecast,dtype=torch.float64))
        self.register_buffer('projection',None if projection is None else torch.as_tensor(projection))
        self.register_buffer('theta',torch.as_tensor(theta,dtype=torch.float64))
        self.register_buffer('scale',torch.as_tensor(scale,dtype=torch.float64))

    def forward(self,mean,q,context,velocity=None,coefficients=None):
        # Context columns are current and first depth means, command, and walk age.
        depth,initial,command,age=context.unbind(1)
        result=list(mean.unbind(1))
        t=self.theta if coefficients is None else coefficients
        def add(i,offset):
            result[i]=(result[i].double()+offset/self.scale[i]).float()
        def ramp(x):
            return torch.clamp(x,0.,1.)
        near=ramp((.65-depth)/.16)
        space=ramp((initial-.57)/.13)
        approach=ramp((initial-.748)/.035)
        entry=ramp(1.-age/1.6)
        large=ramp((initial-.75)/.04)
        first=ramp((initial-.775)/.016)
        for side in (0,1):
            hip,knee,pitch,roll=11+side,23+side,25+side,27+side
            flex=ramp((-q[:,pitch]-.48)/.22)
            extend=ramp((q[:,pitch]-.11)/.23)
            tilt=ramp((q[:,roll].abs()-.11)/.12)
            guard=.1+.9*space
            add(pitch,guard*(t[20]*flex-t[21]*extend))
            add(roll,-guard*t[22]*q[:,roll].sign()*tilt)
            bend=ramp((q[:,knee]-.65)/.6)
            stance=ramp((-q[:,pitch]-.22)/.35)
            for i,j in enumerate((hip,knee,pitch)):
                add(j,space*(t[23+i]+flex*t[26+i]+entry*approach*t[29+i]))
                add(j,large*t[32+i]+first*entry*t[35+i])
                add(j,near*torch.clamp(t[i]+bend*t[3+i]+stance*t[6+i],-.22,.22))
            add(roll,-large*t[38]*q[:,roll].sign()*ramp((q[:,roll].abs()-.12)/.1))
            add(15+side,large*(t[39]+entry*t[40]))
            add(19+side,large*t[41])
        add(2,-near*t[9])
        gain=near*ramp((.531-initial)/.012)
        start=ramp(1.-age/1.5)
        for i,axes in enumerate(((15,16),(19,20),(27,28),(5,),(8,))):
            for j in axes:
                add(j,gain*(t[10+i]+start*t[15+i]))
        if self.forecast is not None:
            f=self.forecast
            launch=ramp((initial-.789)/.003)*ramp((.78-age)/.45)
            for offset,axis in enumerate((11,23,25,15,19,27)):
                for side in (0,1):
                    add(axis+side,launch*f[5+offset])
            for axis in range(25,29):
                pos=q[:,axis]+f[0]*velocity[:,axis]
                lo,hi,space_factor,gain=(-.87267,.5236,1.,f[1]) if axis<27 else (-.2618,.2618,.4,f[2])
                margin=space_factor*f[3]
                error=torch.minimum(torch.maximum(pos,lo+margin),hi-margin)-pos
                add(axis,space*torch.clamp(error*gain,-.35,.35))
            if self.has_roll_cap:
                for axis in (27,28):
                    value=result[axis].double()*self.scale[axis]
                    sense=q[:,axis]+.020*velocity[:,axis]
                    k=space*ramp((sense.abs()-(.2618-f[11]))/.012)
                    value=value-k*sense.sign()*torch.clamp_min(sense.sign()*value-f[12],0.)
                    result[axis]=(value/self.scale[axis]).float()
        action=torch.where(command[:,None]>0,torch.stack(result,1),mean)
        if self.projection is not None:
            action=torch.minimum(torch.maximum(action.double(),self.projection[0]),self.projection[1]).float()
        return action


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(folder):
    hw=json.loads((folder/'after1/hardware.json').read_text())
    model=folder/folder.name
    recipe=json.loads((model/'residual.json').read_text())
    if recipe['base']!=json.loads((model/'export.json').read_text())['sha256']:
        raise ValueError('base SHA')
    theta=np.asarray(recipe['theta'])
    if theta.shape!=(42,) or not np.isfinite(theta).all():
        raise ValueError('feedback')
    order=np.argsort(hw['actor_indices'])
    rounded=np.broadcast_to(hw['action_scale_rad'],(29,))[order]
    # The official loader uses the YAML precision, not the saved PhysX float32 copy.
    node=yaml.compose((model/'params/env.yaml').read_text(),Loader=yaml.SafeLoader)
    for key in ('actions','joint_pos','scale'):
        node=next(v for k,v in node.value if k.value==key)
    rules=[(k.value,float(v.value)) for k,v in node.value]
    names=np.array(hw['order_physx'])[order]
    scale=np.array([next(value for pattern,value in rules if re.fullmatch(pattern,name)) for name in names])
    if not np.array_equal(rounded.astype('f'),scale.astype('f')):
        raise ValueError('actuator scale mismatch')
    projection=None
    if 'action_projection' in recipe:
        b=json.loads((model/'action_bounds.json').read_text())
        limits=np.asarray(b['bounds'])
        physical=np.array([hw['position_lower_rad'],hw['position_upper_rad']])[:,order]
        if b['names']!=names.tolist() or np.max(abs(physical-limits))>1e-6:
            raise ValueError('projection limits')
        init=yaml.compose((model/'params/env.yaml').read_text(),Loader=yaml.SafeLoader)
        for key in ('scene','robot','init_state','joint_pos'):
            init=next(v for k,v in init.value if k.value==key)
        settings=[(k.value,float(v.value)) for k,v in init.value]
        default=np.array([next((v for k,v in settings if re.fullmatch(k,name)),0.) for name in names])
        sign=np.array(hw['actor_to_physx_sign'])[order]
        action=(limits*sign-default)/scale
        projection=np.array([action.min(0)+2.e-6/scale,action.max(0)-2.e-6/scale])
    forecast=recipe.get('forecast')
    if forecast is not None:
        if len(forecast) not in (11,13) or not np.isfinite(forecast).all() or bool(forecast[4])!=(projection is not None):
            raise ValueError('forecast settings')
        if digest_file(folder/'source/protect.py')!=recipe['protect_sha256']:
            raise ValueError('forecast source')
    net=Feedback(theta,scale,projection,forecast).eval()
    return net,rounded,recipe,model


def build(folder, frozen=None):
    net,rounded,recipe,model=prepare(folder)
    theta=net.theta.numpy()
    scale=net.scale.numpy()
    projection=net.projection.numpy() if net.projection is not None else None
    forecast=recipe.get('forecast')
    rng=np.random.default_rng(927)
    n=2048
    mean=rng.standard_normal((n,29)).astype('f')
    q=rng.uniform(-1.1,1.4,(n,29))
    context=rng.uniform([.32,.4,0.,0.],[.85,.85,.55,3.],(n,4))
    context[:100,2]=0.
    context[100:200,0]=.65
    context[200:205,1]=[.531,.57,.748,.75,.775]
    inputs={'mean':mean,'joint':q,'context':context}
    if forecast is not None:
        inputs['velocity']=rng.uniform(-15.,15.,(n,29))
    tensors=tuple(torch.from_numpy(v) for v in inputs.values())
    onnx_path=model/'feedback.onnx'
    if frozen is None:
        torch.onnx.export(net,tuple(v[:1] for v in tensors),onnx_path,opset_version=17,
            input_names=list(inputs),output_names=['action'],
            dynamic_axes={k:{0:'batch'} for k in (*inputs,'action')})
    else:
        # An existing immutable correction graph must pass the same 2,048 numerical checks.
        onnx_path.write_bytes(Path(frozen).read_bytes())
    onnx.checker.check_model(str(onnx_path))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    out=ort.InferenceSession(str(onnx_path),sess_options=opts,providers=['CPUExecutionProvider']).run(None,inputs)[0]
    torch_out=net(*tensors).detach().numpy()
    ref=np.stack([adjust(x,np.array([de]),j,[cmd],scale,theta,init,age)
                  for x,j,(de,init,cmd,age) in zip(mean,q,context)])
    if forecast is not None:
        from protect import predict
        for i,(_,initial,cmd,age) in enumerate(context):
            if cmd>0.:
                ref[i]=predict(ref[i],q[i],inputs['velocity'][i],scale,forecast,initial,age)
    if projection is not None:
        ref=np.clip(ref,projection[0],projection[1]).astype('f')
    parity=dict(projected=projection is not None,samples=n,scale_source='params/env.yaml',max_scale_rounding=float(abs(rounded-scale).max()),numpy_onnx=float(abs(out-ref).max()),
        numpy_torch=float(abs(torch_out-ref).max()),torch_onnx=float(abs(torch_out-out).max()),
        feedback_sha256=hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        recipe_sha256=hashlib.sha256((model/'residual.json').read_bytes()).hexdigest(),
        base_sha256=recipe['base'])
    print(folder,parity,flush=True)
    if not np.isfinite(out).all() or not max(parity[k] for k in ('numpy_onnx','numpy_torch','torch_onnx'))<1.e-5:
        raise ValueError('feedback parity')
    (model/'feedback.json').write_text(json.dumps(parity,indent=2)+'\n')


if __name__=='__main__':
    for arg in sys.argv[1:]:
        build(Path(arg))
