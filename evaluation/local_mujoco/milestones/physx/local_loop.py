"""Replay frozen ONNX controller on an isolated Isaac Lab scene, with full-rate evidence."""
from pathlib import Path
import json, hashlib, time
from collections import defaultdict
import numpy as np
import torch
import onnxruntime as ort
from simulation.isaaclab.stair_gpu_judge import (PhysXContactReducer, SequentialGPUJudge,
    ankle_samples, ankle_overlap, leg_onset)
from simulation.isaaclab.stair_sequential import TERMS
from simulation.isaaclab.stair_vector_env import DT,POLICY_TICKS

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def host(x):
    return x.detach().cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x)

class Frozen:
    def __init__(self,model,env):
        d=Path('pilots')/model/model
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=opts.inter_op_num_threads=1
        self.hashes={}
        def graph(name):
            self.hashes[name]=sha(d/name)
            return ort.InferenceSession(str(d/name),sess_options=opts,providers=['CPUExecutionProvider'])
        self.encoder=graph('exported/0-depth_encoder.onnx')
        self.actor=graph('exported/actor.onnx')
        self.feedback=graph('feedback.onnx') if (d/'feedback.onnx').is_file() else None
        if self.feedback:
            m=json.loads((d/'feedback.json').read_text())
            assert m['feedback_sha256']==self.hashes['feedback.onnx']
            assert m['recipe_sha256']==sha(d/'residual.json')
            self.has_speed='velocity' in {ip.name for ip in self.feedback.get_inputs()}
        self.q0=host((env.joints.q_default*env.joints.sign)[env.joints.inverse_mapping]).astype(np.float64)
        self.first=None
    def infer(self,env,sig,body,depth):
        depth=np.ascontiguousarray(host(depth),dtype=np.float32)
        body=np.ascontiguousarray(host(body),dtype=np.float32)
        means=depth[:,-1].mean(axis=(1,2))
        if self.first is None:self.first=means.copy()
        cmd=host(sig['command'])
        joint=host(sig['q_rel']).astype(np.float64)+self.q0
        velocity=host(sig['dq']).astype(np.float64)
        age=max(0.,env.tick*DT-1.)
        raw=[];output=[]
        for i in range(len(depth)):
            latent=self.encoder.run(None,{self.encoder.get_inputs()[0].name:depth[i:i+1]})[0]
            inp=np.concatenate((body[i:i+1],latent.reshape(1,-1)),axis=1)
            base=self.actor.run(None,{self.actor.get_inputs()[0].name:inp})[0]
            raw.append(base[0])
            if self.feedback:
                ctx=np.array([[means[i],self.first[i],cmd[i,0],age]],dtype=np.float64)
                feed=dict(mean=base,joint=joint[i:i+1],context=ctx)
                if self.has_speed:feed['velocity']=velocity[i:i+1]
                base=self.feedback.run(None,feed)[0]
            output.append(base[0])
        action=np.stack(output)
        assert action.shape==(len(depth),29) and np.isfinite(action).all()
        return torch.from_numpy(action.astype(np.float32)).to(env.device),np.stack(raw),means

def contacts(env,tick,active):
    rows=[]
    links=len(env.terrain_sensor_links)
    for grp,(names,ids,view) in enumerate(env.contact_views):
        force,point,normal,separation,counts,starts=view.get_contact_data(dt=DT)
        c=host(counts);s=host(starts)
        assert c.shape==s.shape==(len(ids)*links,len(names))
        assert 0<=c.sum()<len(force) and (c>=0).all()
        if not c.any():continue
        f,p,n,h=map(host,(force,point,normal,separation))
        for j,k in zip(*np.nonzero(c)):
            lane=ids[j//links]
            if not active[lane]:continue
            a,b=int(s[j,k]),int(s[j,k])+int(c[j,k])
            assert 0<=a<b<=len(f)
            for m in range(a,b):
                rows.append((tick,lane,int(j%links),grp,int(k),float(f[m].item()),
                             *p[m].tolist(),*n[m].tolist(),float(h[m].item())))
    return rows

@torch.no_grad()
def simulate(env,policy,model,out,horizon,options,controller=None):
    assert 0<horizon<=7000 and horizon%POLICY_TICKS==0
    lag='delay' in options
    if controller is None:
        controller=Frozen(model,env)
    judge=SequentialGPUJudge(env.courses,env.all_masses,env.device,env.joints.names)
    reducer=PhysXContactReducer(env)
    pitch_ids=[env.robot.body_names.index(side+'_ankle_pitch_link') for side in ('left','right')]
    knee_ids=[env.robot.body_names.index(side+'_knee_link') for side in ('left','right')]
    pitch_points=ankle_samples(env.stage,env.robot_prim_path,env.device)
    rearm=round(.1/DT)
    gap=torch.full((env.count,2),rearm,dtype=torch.int32,device=env.device)
    final=np.zeros(env.count,np.int32)
    record=defaultdict(list)
    points=[]
    wall=time.monotonic()
    def keep(prefix='',**values):
        for k,v in values.items():record[prefix+k].append(host(v).copy())
    def flush(index):
        if not record:return
        a={k:np.stack(v) for k,v in record.items()}
        a['contact']=np.asarray(points,dtype=np.float64).reshape(-1,13)
        assert all(np.isfinite(v).all() for v in a.values())
        np.savez_compressed(out/f'physx-{index:06d}.npz',**a)
        record.clear();points.clear()
    keep('init_',**env.state)
    for t in range(0,horizon,POLICY_TICKS):
        assert t==env.tick
        cmd=env.lanes_t.new_zeros((env.count,3))
        if t>=200:cmd[:,0]=.5
        sig=env.observe(cmd)
        body,depth=policy.observe(t,**sig)
        assert (policy.depth_frame_ids[-1]==max(0,t//4-1)).all()
        raw,mean,dm=controller.infer(env,sig,body,depth)
        policy.record_actions(raw)
        targets=env._targets(raw)
        if not lag:env.delay_ticks.zero_()
        keep('ctrl_',tick=t,command=cmd,body=body,depth=depth[:,-1],depth_ids=np.stack(policy.depth_frame_ids),
             mean=mean,depth_mean=dm,action=raw,delay=env.delay_ticks,**targets)
        for substep in range(POLICY_TICKS):
            active=env.active_t
            live=host(active)
            before=env.state
            target=torch.where(substep<env.delay_ticks,env.old_target,env.previous_target)
            request=env.joints.kp*(target-before['q'])-env.joints.kd*before['dq']
            tau=request.clamp(-env.joints.torque,env.joints.torque)
            env.view.set_dof_actuation_forces(torch.where(active[:,None],tau,0.).contiguous(),env.indices)
            env.sim.step(render=False)
            env.tick+=1
            env.robot.update(DT)
            candidate=env._read_state()
            invalid=env._invalid(candidate)
            load,speed_force,floor,impact=reducer.read(before,candidate,invalid,sample=substep==0)
            pose=env.robot.data.body_link_pose_w[:,pitch_ids]
            pitch=ankle_overlap(judge,pose,pitch_points,env.lanes_t,env.lane_z_t)
            event=leg_onset(gap,reducer.knee_hits|pitch,active&~invalid,rearm)
            terms,reason=judge.step(candidate,env.lanes_t,load,speed_force,floor,impact,active,invalid,
                                    raw=raw if substep==0 else None,moments=reducer.moments)
            done=active&(reason!=0)
            keep(tick=env.tick,active=active,applied=target,requested=request,pitch_pose=pose,pitch=pitch,
                 knee_pose=env.robot.data.body_link_pose_w[:,knee_ids],onset=event,knee=reducer.knee_hits,load=load,weighted_speed=speed_force,
                 impact=impact,floor=floor,reason=reason,level=judge.level,terms=terms,**candidate)
            points.extend(contacts(env,env.tick,live))
            end=host(done)
            final[end]=host(reason)[end]
            env.state=candidate
            env.active_t=active&~done
            if end.any():
                env.place_reset_lanes(done.nonzero().flatten())
            if final.all():break
            policy.capture_lanes(env,env.tick)
        if env.tick%400==0 or final.all():
            print('CHECK tick',env.tick,float(time.monotonic()-wall),final.tolist(),flush=True)
            flush(env.tick)
        if final.all():break
    flush(env.tick)
    assert env.sim.current_time_step_index-env.engine_start==env.tick
    summary=dict(ticks=env.tick,reason=final.tolist(),level=host(judge.level).tolist(),
                 terms=TERMS,lag=lag,graphs=controller.hashes,
                 contact=['tick','lane','link','group','surface','force','x','y','z','nx','ny','nz','separation'],
                 seconds=time.monotonic()-wall,archives={p.name:sha(p) for p in sorted(out.glob('physx-*.npz'))})
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
