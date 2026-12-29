"""Replay one unchanged fixed-policy run and inspect the joint limit row in MuJoCo."""
import copy
import os
import sys
import tempfile
import json
from pathlib import Path
import numpy as np
import mujoco as mj

sys.path.insert(0, str(Path('source').resolve()))
import raw_eval as ev


def replay(mode, direction, number, axis):
    import re
    if not re.fullmatch(r'gpu[01]_u[0-9]+',mode) or direction not in ('UP','DOWN') or not 1<=number<=100:
        raise ValueError('expected a fixed GPU panel and a valid start')
    profile = int(mode[3])
    if os.environ.get('G1_RECORD_ACTOR_IMU','0')!=str(profile):
        raise ValueError('expected same IMU recording flag as milestone.sh')
    source = Path.cwd()
    saved, = [row for row in map(json.loads, open(source/'output'/(mode+'.jsonl')))
              if row['index']==number and row['di']==direction]
    with tempfile.TemporaryDirectory(prefix='g1-check-limit-') as tmp:
        root = Path(tmp)
        for entry in ('source', mode, f'after{profile}'):
            (root/entry).symlink_to(source/entry, target_is_directory=True)
        (root/'output'/mode).mkdir(parents=True)
        os.chdir(root)
        try:
            ev.mode = mode
            current = ev.trial((mode,direction,number,.50,.18,.29,10,profile))
            assert current == saved, (current['sha256'], saved['sha256'])
            with np.load(root/'output'/mode/(current['id']+'.npz'),allow_pickle=False) as data:
                state,control = data['state'],data['control']
                bounds = data['bounds']
            r,_,_ = ev.e._build_robot(ev.xml,direction,ev.cache[mode].cfg, terrain_fix='thick_col',mu=1.,
                  pelvis_x_m=1.-saved['dist'],initial_y_m=saved['initial_y_m'],initial_yaw_deg=0.,
                  initial_knee_offset_rad=0.,camera_hz=saved['depth'],camera_delay_s=saved['delay'],
                  camera_rng=np.random.default_rng(saved['seed']+1000003),landing_hold_s=1.,hw_profile='edu_aligned')
            m,d=r.model,r.data
            m.opt.timestep=1./saved['hz']
            mj.mj_forward(m,d)
            names=ev.rollout.JOINTS
            ids=np.array([m.joint(k).id for k in names])
            idx=names.index(axis)
            jid=ids[idx]
            low,high=m.jnt_range[jid]
            flags=int(m.opt.disableflags)
            limits_off=flags & int(mj.mjtDisableBit.mjDSBL_LIMIT | mj.mjtDisableBit.mjDSBL_CONSTRAINT)
            info=dict(version=mj.__version__,policy=mode,di=direction,joint=axis,hz=saved['hz'],
                      replay_hash_ok=True,enabled=int(np.count_nonzero(m.jnt_limited[ids])),
                      limit_disabled=bool(limits_off),timestep=m.opt.timestep,margin=m.jnt_margin[jid],
                      solref=m.jnt_solref[jid].tolist(),solimp=m.jnt_solimp[jid].tolist(),
                      range_max_delta=float(abs(m.jnt_range[ids]-bounds[2:4].T).max()),
                      urdf=bounds[:2,idx].tolist(),range=[low,high],torque_cap=bounds[5,idx],
                      motor_limited=int(m.actuator_ctrllimited[r.motor[idx]]),outcome=saved['outcome'])
            clipped=control[:,7:36].clip(r.limits.lower,r.limits.upper)
            assert (clipped>=bounds[2]).all() and (clipped<=bounds[3]).all()
            factor=saved['hz']//50
            logs=[]
            # Start branches from the exact state before the last crossing leading to peak excursion.
            excess=np.maximum.reduce([low-state[:,idx],state[:,idx]-high,np.zeros(len(state))])
            peak=int(np.argmax(excess))
            assert excess[peak]>0
            first=peak
            while first>0 and excess[first-1]>0:
                first-=1
            commands=[]
            residual=0.
            for t in range(len(state)):
                step=t//factor
                u=clipped[step]
                q=d.qpos[r.qidx[idx]]
                v=d.qvel[r.vidx[idx]]
                d.ctrl[r.motor]=np.clip(r.kp*(u-d.qpos[r.qidx])-r.kd*d.qvel[r.vidx],r.ctrl_lower,r.ctrl_upper)
                if t==first:
                    initial=copy.copy(d)
                if first<=t<=peak:
                    commands.append(d.ctrl.copy())
                mj.mj_step(m,d)
                err=np.abs(state[t]-np.r_[d.qpos[r.qidx],d.qvel[r.vidx],d.qfrc_actuator[r.vidx]]).max()
                residual=max(residual,err)
                rows=(d.efc_type==mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)&(d.efc_id==jid)
                end=d.qpos[r.qidx[idx]]
                logs.append(dict(tick=t+1,pre_q=q,pre_v=v,raw=control[step,7+idx],command=u[idx],
                                 actuator=d.qfrc_actuator[r.vidx[idx]],post_q=end,
                                 excess=max(low-end,end-high,0.),row=bool(rows.any()),
                                 constraint_force=float(d.efc_force[rows].sum())))
                if t%factor==factor-1:
                    mj.mj_forward(m,d)
            info['max_error']=residual
            info['active_ticks']=sum(z['row'] for z in logs)
            info['force_ticks']=sum(z['constraint_force']>0 for z in logs)
            info['over_ticks']=int(sum(z['excess']>0 for z in logs))
            info['peak_clipped_target_excess']=max(np.maximum(bounds[2]-clipped,clipped-bounds[3]).max(),0.)
            info['max_motor_excess']=max(float((abs(state[:,58:])-bounds[5]).max()),0.)
            i=int(np.argmax([z['excess'] for z in logs]))
            a=i
            while a>0 and logs[a-1]['excess']>0:a-=1
            info['first_in_peak_run']=logs[a]
            info['peak']=logs[i]
            info['next_tick']=logs[a+1] if a+1<len(logs) else None
            assert i==peak and first==a
            # Fixed torque playback isolates integration/constraint timing, not closed-loop success.
            info['step_sweep']=[]
            for subdivisions in (1,2,5,10,20):
                test=copy.copy(m)
                test.opt.timestep=m.opt.timestep/subdivisions
                branch=copy.copy(initial)
                largest=0.
                for k,command in enumerate(commands):
                    branch.ctrl[:]=command
                    for _ in range(subdivisions):
                        mj.mj_step(test,branch)
                        pos=branch.qpos[r.qidx[idx]]
                        largest=max(largest,pos-high,low-pos)
                    if (a+k)%factor==factor-1:
                        mj.mj_forward(test,branch)
                if subdivisions==1:
                    assert abs(largest-excess[peak])<1.e-10
                info['step_sweep'].append(dict(step_ms=1000*test.opt.timestep,
                                              interval_ms=1000*len(commands)*m.opt.timestep,
                                              peak_excess_deg=np.degrees(largest),q_end=pos))
            assert residual<1.e-6
            assert info['enabled']==29 and not limits_off and info['range_max_delta']<1.e-6
            assert info['peak_clipped_target_excess']==0. and info['max_motor_excess']<1.e-6
            print(json.dumps(info,allow_nan=False),flush=True)
        finally:
            os.chdir(source)


if __name__=='__main__':
    replay(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4])
