"""Reconstruct encoder stacks and control maps from saved PhysX evidence, without Isaac."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort


def load(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(folder):
    m=load(folder/'meta.json')
    s=load(folder/'summary.json')
    h=m['robot']
    model=Path('pilots')/m['model']/m['model']
    dynamic=bool(m.get('training',False))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    def graph(key):
        path=(model/key) if key!='dynamic.onnx' else Path('physx/search')/key
        assert digest(path)==s['graphs'][key]
        return ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
    enc=graph('exported/0-depth_encoder.onnx')
    actor=graph('exported/actor.onnx')
    fb=graph('dynamic.onnx' if dynamic else 'feedback.onnx') if 'feedback.onnx' in s['graphs'] else None
    velocity=fb and any(x.name=='velocity' for x in fb.get_inputs())
    keys=('ctrl_depth','ctrl_body','ctrl_action','ctrl_tick','ctrl_mean','ctrl_mapped_target','ctrl_applied_target',
          'ctrl_position_target','ctrl_depth_ids','ctrl_command','ctrl_depth_mean','active','q','dq','init_q','init_dq')
    raw={k:[] for k in keys}
    for file,sha in sorted(s['archives'].items()):
        assert digest(folder/file)==sha
        with np.load(folder/file,allow_pickle=False) as z:
            for k in raw:
                if k in z:raw[k].append(z[k])
    a={k:np.concatenate(v) for k,v in raw.items()}
    t=a['ctrl_tick']
    assert np.array_equal(t,np.arange(0,s['ticks'],4))
    active=a['active'][t]
    mapping=np.array(h['actor_indices'])
    inverse=np.argsort(mapping)
    assert np.array_equal(mapping[inverse],np.arange(29))
    def array(field):
        return np.asarray(h[field],dtype='f')
    default,sign,scale=map(array,['q_default_rad','actor_to_physx_sign','action_scale_rad'])
    q=np.concatenate([a['init_q'],a['q'][:-1]])[t]
    dq=np.concatenate([a['init_dq'],a['dq'][:-1]])[t]
    relative=((q-default)*sign)[:,:,inverse]
    joint=relative.astype(np.float64)+(default*sign)[inverse].astype(np.float64)
    speed=(dq*sign)[:,:,inverse]
    prev=np.zeros_like(a['ctrl_action'])
    prev[1:]=a['ctrl_action'][:-1]
    body=a['ctrl_body']
    np.testing.assert_array_equal(body[:,:,-29:][active],prev[active])
    np.testing.assert_allclose(body[:,:,9*8+29*7:9*8+29*8][active],relative[active],atol=1.e-6,rtol=0)
    mapped=default+scale*a['ctrl_action'][:,:,mapping]*sign
    clipped=np.clip(mapped,array('position_lower_rad'),array('position_upper_rad'))
    for k,v in [('ctrl_mapped_target',mapped),('ctrl_position_target',clipped),('ctrl_applied_target',clipped)]:
        np.testing.assert_allclose(a[k][active],v[active],rtol=0,atol=2.e-6,err_msg=k)
    depth=a['ctrl_depth']
    dm=depth.mean(axis=(2,3))
    np.testing.assert_allclose(dm[active],a['ctrl_depth_mean'][active],atol=2.e-7,rtol=0)
    ea=ef=0.
    for i,j in zip(*np.nonzero(active)):
        ids=a['ctrl_depth_ids'][i,:,j]
        np.testing.assert_array_equal(ids,np.maximum(0,i+np.arange(-36,0,5)))
        # Received frame zero is repeated on startup; frame k>0 is delivered at control k+1.
        stack=depth[np.where(ids==0,0,ids+1),j]
        latent=enc.run(None,{enc.get_inputs()[0].name:stack[None]})[0]
        inp=np.concatenate([body[i,j],latent.flatten()])[None]
        mean=actor.run(None,{actor.get_inputs()[0].name:inp})[0]
        ea=max(ea,float(abs(mean[0]-a['ctrl_mean'][i,j]).max()))
        action=mean
        if fb:
            ctx=np.array([[dm[i,j],dm[0,j],a['ctrl_command'][i,j,0],max(0.,t[i]*.005-1.)]],np.float64)
            inp=dict(mean=mean,context=ctx,joint=joint[i,j][None])
            if velocity:inp['velocity']=speed[i,j][None].astype(np.float64)
            if dynamic:inp['coefficients']=np.asarray(m['population'][m['assignment'][j]],dtype=np.float64)
            action=fb.run(None,inp)[0]
        ef=max(ef,float(abs(action[0]-a['ctrl_action'][i,j]).max()))
        assert np.isfinite(action).all() and np.isfinite(mean).all()
        if max(ea,ef)>=1.e-5:
            raise ValueError((str(folder),i,j,ea,ef))
    return dict(model=m['model'],batches=len(m['indices']),frames=int(active.sum()),actor=ea,action=ef,
                target=float(abs(mapped-a['ctrl_mapped_target'])[active].max()),summary=digest(folder/'summary.json'))


if __name__=='__main__':
    for p in sys.argv[1:]:
        print(p,json.dumps(check(Path(p))),flush=True)
