"""Use the same frozen velocity-aware ankle correction in local training and evaluation."""
from pathlib import Path
import hashlib
import json
import numpy as np
import onnxruntime as ort

import raw_eval as env
from protect import predict
from residual import adjust


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


class RollPolicy(env.rollout.StairPolicy):
    def __init__(self):
        super().__init__('gpu1_u346',config_path=env.cfg,verify_public_sha256=False)
        src=Path('source')
        cfg=read(src/'cap.json')
        info=read(src/'dynamic.json')
        assert digest(src/'cap.json')==info['recipe']
        assert digest(src/'residual.py')==cfg['code'] and digest(src/'protect.py')==cfg['protect_sha256']
        assert digest(src/'dynamic.onnx')==info['graph']
        assert cfg['base']==info['base']==self.model_info['export_json']['sha256']
        assert cfg['training_checkpoint']=='71cac944955fb4d762aec6f8eb90faded663a8db7a272def47df6810cfa723ee'
        self.config=cfg['forecast']
        assert self.config==[.018,2.,1.5,.03,0,0.,.06,.04,0.,0.,-.04,.054,.10]
        load=env.rollout.resolve
        rules=self.cfg['scene']['robot']['init_state']['joint_pos']
        self.home=np.array([load(rules,j,0.) for j in env.rollout.JOINTS])
        actions=self.cfg['actions']['joint_pos']['scale']
        self.scale=np.array([load(actions,j) for j in env.rollout.JOINTS])
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=opts.inter_op_num_threads=1
        self.graph=ort.InferenceSession(str(src/'dynamic.onnx'),opts,providers=['CPUExecutionProvider'])
        self.identity=info['graph']

    def reset_candidate(self,theta):
        self.theta=np.array(theta,dtype=np.float64)
        assert self.theta.shape==(42,) and np.isfinite(self.theta).all()
        self.t=0.
        self.calls=0
        self.changed=0
        self.first=None
        self.worst=0.

    def action(self,omega,gravity,cmd,qr,qd,depth,ts):
        raw=super().action(omega,gravity,cmd,qr,qd,depth,ts)
        if self.first is None:
            self.first=float(depth.mean())
        age=max(0.,self.t-1.)
        q=qr+self.home
        ref=adjust(raw,depth,q,cmd,self.scale,self.theta,self.first,age)
        if cmd[0]>0:
            start=ref.copy()
            ref=predict(ref,q,qd,self.scale,self.config,self.first,age)
            self.changed+=int(not np.array_equal(ref,start))
        ctx=np.array([[float(depth.mean()),self.first,cmd[0],age]],dtype=np.float64)
        feed=dict(mean=raw[None],joint=q[None].astype(np.float64),context=ctx,
                  coefficients=self.theta,velocity=qd[None].astype(np.float64))
        final=self.graph.run(None,feed)[0][0]
        err=float(np.max(np.abs(ref-final)))
        assert 0.<=err<1.e-5
        self.worst=max(self.worst,err)
        self.calls+=1
        self.prev=final
        for _ in range(4):
            self.t+=.005
        return final


def trial(args,theta,variant):
    assert args[0]=='gpu1_u346' and args[-1]==1
    if args[0] not in env.cache:
        env.cache[args[0]]=RollPolicy()
    policy=env.cache[args[0]]
    policy.reset_candidate(theta)
    obs=env.trial(args,variant=variant)
    assert policy.calls==obs['frames']
    obs.update(training_graph=policy.identity,feedback_error=policy.worst,corrected=policy.changed)
    return obs
