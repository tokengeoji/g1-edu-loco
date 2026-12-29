# Author: Codex
import sys,json,random,os
sys.path[:0]=['source','/workspace/runs/edu_sim2sim_stage/sim_snap']
from simulation.policy import rollout
from pathlib import Path
import numpy as np,mujoco
import eng5_depth_hz_runner as e,eng5_scene as sc
xml=Path('/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml')
cfg=Path('/workspace/simulation/vendor/hiking_stair')

import math, time, hashlib, multiprocessing as mp
base = json.load(open('source/matrix_50.json'))['episodes']
sc.ARRIVAL_FLAT_LEN_M=2.5
cache={}
def trial(args, *, theta=None, variant="", command_delay=False, operator=None):
    model, di, index, speed, rise, go, n, profile = args
    ep = next(t for t in base if t['index']==index and t['direction']==di)
    entry=getattr(operator,'entry',None)
    landing_distance=getattr(entry,'landing_distance',1.)
    brake_ankles=getattr(entry,'brake_ankles',None)
    trip_log=getattr(entry,'trip_log',None)
    if not (np.isfinite(landing_distance) and landing_distance >= 1.):
        raise ValueError('invalid landing distance')
    if entry is not None:
        assert profile==1
        if model!='gpu1_physxfit_200':
            assert model in ('gpu1_public','gpu1_u346') and entry.variant in (model[5:],model[5:]+'_limit')
            assert theta is None and not (Path(model)/'residual.json').exists()
        assert not command_delay or getattr(entry, 'delay_test', False)
        ep=entry.episode(ep)
    seed = ep['seed']
    random.seed(seed);np.random.seed(seed)
    hw=json.load(open(f'after{profile}/hardware.json'))
    hz,depth=hw['physics_hz'],hw['depth_hz']
    sample_at_60 = getattr(entry,'probe',None)=='depth60'
    if sample_at_60:
        if (profile,hz,depth)!=(1,200,50):
            raise ValueError('unexpected depth test profile')
        depth=60
        trip_log['depth_hz']=depth
        trip_log['image_age_ms']={}
    delay=.020 if profile==1 else 0.
    if model not in cache: cache[model]=rollout.StairPolicy(model,config_path=cfg,verify_public_sha256=False)
    policy=cache[model]
    policy.prev=np.zeros(29,np.float32);policy.depth_history.clear()
    for h in policy.histories.values(): h.clear()
    policy.delay_ticks=0
    policy.last_actor_input=policy.last_encoder_input=policy.last_frame_times_s=None
    sc.RISER_HEIGHT_M=rise;sc.GOING_M=go;sc.STEP_COUNT=n;sc.TOTAL_RISE_M=n*rise
    mu=getattr(entry,'friction',1.)
    r,boxes,js=e._build_robot(xml,di,policy.cfg,terrain_fix='thick_col',mu=mu,pelvis_x_m=1.-ep['dist_to_first_step_m'],initial_y_m=ep['initial_y_m'],initial_yaw_deg=0.,initial_knee_offset_rad=0.,camera_hz=depth,camera_delay_s=delay,camera_rng=np.random.default_rng(seed+1000003),landing_hold_s=1.,hw_profile='edu_aligned')
    recipe=Path(model)/'residual.json'
    fingerprint=policy.model_info['export_json']['sha256']
    feedback_error=0.
    replay=[] if os.environ.get("G1_F200B_PROBE")=="1" else None
    preproject=None
    forecast=None
    startup=None
    if model.startswith('gpu1_f200b_') and model.endswith(('_first3','_reserve','_median_slew')):
        from startup_frames import FirstThree
        startup=FirstThree()
        images=[]
    bound_only = getattr(entry,'variant',None) in ('public_limit','u346_limit')
    if bound_only:
        # Same position projection and previous-action convention as F200.
        # No residual model and no change to the Actor or Encoder weights.
        a=(r.limits.lower*rollout.SIGNS-r.default)/r.action_scale
        b=(r.limits.upper*rollout.SIGNS-r.default)/r.action_scale
        lower,upper=np.minimum(a,b)+2.e-6/r.action_scale,np.maximum(a,b)-2.e-6/r.action_scale
    if recipe.is_file():
        import onnxruntime as ort
        if theta is not None:
            raise ValueError('simultaneous residual sources')
        info=json.loads(recipe.read_text())
        parity=json.loads((Path(model)/'feedback.json').read_text())
        assert info['base']==fingerprint==parity['base_sha256']
        fingerprint=hashlib.sha256(recipe.read_bytes()).hexdigest()
        assert fingerprint==parity['recipe_sha256']
        theta=np.asarray(info['theta'])
        forecast=info.get('forecast')
        if forecast is not None:
            from protect import predict
            assert hashlib.sha256(Path('source/protect.py').read_bytes()).hexdigest()==info['protect_sha256']
            assert len(forecast) in (11,13) and bool(forecast[4])==('action_projection' in info)
        if 'action_projection' in info:
            preproject=[]
            a=(r.limits.lower*rollout.SIGNS-r.default)/r.action_scale
            b=(r.limits.upper*rollout.SIGNS-r.default)/r.action_scale
            lower,upper=np.minimum(a,b)+2.e-6/r.action_scale,np.maximum(a,b)-2.e-6/r.action_scale
        if not hasattr(policy,'feedback'):
            graph=Path(model)/'feedback.onnx'
            assert hashlib.sha256(graph.read_bytes()).hexdigest()==parity['feedback_sha256']
            opts=ort.SessionOptions()
            opts.inter_op_num_threads=opts.intra_op_num_threads=1
            policy.feedback=ort.InferenceSession(str(graph),sess_options=opts,providers=['CPUExecutionProvider'])
    if theta is not None:
        from residual import adjust
        if not hasattr(policy,'frozen'):
            policy.frozen=policy.action
        initial_depth=None
        use_onnx=recipe.is_file()
        def adapted(omega,gravity,cmd,qr,qd,depth,ts):
            nonlocal initial_depth,feedback_error
            if startup is not None and len(startup.samples)<3:
                count=len(startup.samples)
                initial_depth=startup.update(ts,float(depth.mean()),cmd[0])
                if len(startup.samples)>count:
                    images.append(depth.copy())
            elif initial_depth is None:
                initial_depth=float(depth.mean())
            raw=policy.frozen(omega,gravity,cmd,qr,qd,depth,ts)
            age=max(0.,r.data.time-1.) if entry is None else entry.age(t)
            joint=qr+r.default
            policy.prev=adjust(raw,depth,joint,cmd,r.action_scale,theta,initial_depth,age)
            if forecast is not None and cmd[0]>0:
                policy.prev=predict(policy.prev,joint,qd,r.action_scale,forecast,initial_depth,age)
            if preproject is not None:
                preproject.append(policy.prev.copy())
                policy.prev=np.clip(policy.prev,lower,upper).astype(np.float32)
            if use_onnx:
                ctx=np.array([[float(depth.mean()),initial_depth,cmd[0],age]],dtype=np.float64)
                feed=dict(mean=raw[None],joint=joint[None].astype(np.float64),context=ctx)
                if forecast is not None:
                    feed['velocity']=qd[None].astype(np.float64)
                action=policy.feedback.run(None,feed)[0][0]
                assert np.isfinite(action).all()
                feedback_error=max(feedback_error,float(abs(action-policy.prev).max()))
                assert feedback_error<1.e-5
                if replay is not None and (t==0 or t%100==50):
                    # Small, deterministic sample of inputs seen by the deployed graph.
                    replay.append((t,policy.last_actor_input[0,:768].copy(),
                                   policy.last_encoder_input[0].copy(),joint.copy(),ctx[0].copy(),
                                   raw.copy(),action.copy()))
                policy.prev=action
            return policy.prev
        policy.action=adapted
    elif hasattr(policy,'frozen'):
        policy.action=policy.frozen
    m,d=r.model,r.data
    m.opt.timestep=1./hz
    if entry is not None:
        entry.setup(r,sc)
    mujoco.mj_forward(m,d)
    assert sc.check_t0_containment_and_noncontact(m,d,r.truth,r.feet)['passed']
    assert abs(r.truth['landing_end_x_m'] - (1+n*go+2.5))<1e-6
    ids=[hw['order_physx'].index(name) for name in rollout.JOINTS]
    lo,hi=np.array(hw['position_trip_urdf_bounds_rad'])[ids].T
    for array,key in [(r.kp,'kp_nm_per_rad'),(r.kd,'kd_nm_per_rad_s'),(r.limits.lower,'position_lower_rad'),(r.limits.upper,'position_upper_rad'),(r.limits.velocity,'max_speed_rad_s'),(r.limits.effort,'max_motor_torque_nm')]:
        assert np.allclose(array,np.array(hw[key])[ids],atol=1e-5),key
    assert np.allclose(lo,r.urdf_limits.lower,atol=1e-5) and np.allclose(hi,r.urdf_limits.upper,atol=1e-5)
    hard={i for i in range(m.nbody) if m.body(i).name in ('pelvis','torso_link') or m.body(i).name.startswith('waist_')}
    extra={}
    feet={b:i for i,b in enumerate(r.feet)}
    tid=[m.geom(f'iic_tread_{i+1}').id for i in range(n)]+[-9]
    landing=m.geom("iic_landing").id
    floor=r.cf_id
    for k,ge in enumerate(tid[:-1]):
        assert abs(m.geom_pos[ge,2]+m.geom_size[ge,2] - rise*(k+1 if di=='UP' else n-1-k)) < 1e-7
        assert abs(m.geom_size[ge,0]*2-go)<1e-7
    assert abs(m.geom_size[landing,0]*2-2.5)<1e-7
    weight=m.body_mass.sum()*9.81
    arrival=None;origin=None;both=[False,False];level=dwell=0;endseq=None
    result=None;cmd_ticks=0;flat_ticks=0;vsum=vflat=vmae=0.;last_x=max_x=0.
    passed_at=[]
    kneeids=[rollout.JOINTS.index(s+'_knee_joint') for s in ['left','right']]
    stepcount=0;horizon=35 if n==10 else 14
    cnt=np.zeros((3,29),int);peak=np.zeros((3,29));streak=np.zeros_like(cnt);longest=np.zeros_like(cnt)
    knee_min=1.;edu_max=0.;force=np.zeros(6);vel=np.zeros(6)
    first_violation=None; overflat=0; last_stage=None
    # Record the values used by the judge including the trip-causing state.
    baseid=f"{variant}{model}_{di}_{index:03d}_v{round(speed*100)}_{round(rise*100)}x{round(go*100)}x{n}_p{profile}"
    path=Path("output")/mode/(baseid+".npz")
    trace=np.empty((hz*horizon,87),dtype=np.float64)
    poses=np.full((hz*horizon,14),np.nan,dtype=np.float64)
    pstream=[]; contacts=[]; caught=[-hz,-hz];events=[]
    weight_n=float(weight); checked_vx=[]
    assert np.allclose(m.opt.gravity, [0,0,-9.81])
    assert [m.body(b).name for b in r.feet]==[side+'_ankle_roll_link' for side in ('left','right')]
    root=np.empty((hz*horizon,13))
    actor_imu=[] if os.environ.get("G1_RECORD_ACTOR_IMU")=="1" else None
    contact_extra=[]
    delays=[]
    lag=np.random.default_rng(seed+4309)
    previous=d.qpos[r.qidx].copy()
    rate_test=model.startswith('gpu1_f200b_') and model.endswith('_slew')
    issue_test=model.startswith('gpu1_f200b_') and model.endswith('_reserve')
    if issue_test:
        from issue_bound import constrain
        assert profile==1 and not command_delay
        initial_pd=np.stack([d.qpos[r.qidx],d.qvel[r.vidx]])
        issued=[]
        infeasible=0
    if rate_test:
        assert profile==1 and not command_delay
        held_targets=[previous.copy()]
    if operator is not None:
        state_spec=mujoco.mjtState.mjSTATE_INTEGRATION
        last_good=np.empty(mujoco.mj_stateSize(m,state_spec))
    for t in range(50*horizon):
        if operator is not None:
            operator.wait(t,level)
        cmd=speed if t>=50 else 0.
        kp,kd=r.kp,r.kd
        if entry is not None:
            cmd=entry.command(t,r)
            if entry.flat or entry.switch==t:
                # The built-in walker does not supply its position target in LowState.
                # Change only this input for hardware-transfer diagnostics.
                history=getattr(entry,'history_input',None)
                prior=previous if history is None else history(d.qpos[r.qidx],d.qvel[r.vidx],d.qfrc_actuator[r.vidx])
                policy.prev=((prior*rollout.SIGNS-r.default)/r.action_scale).astype(np.float32)
            if entry.switch==t:
                initial_depth=None
        # Warm the stair network on the observed history without applying its
        # actions on the flat. Its previous action is the physical target above.
        target,_,fid,ts,_,_,_,velocity=e._observe_robot(r,policy,np.array([cmd,0.,0.],np.float32))
        if entry is not None:
            if entry.flat:
                target,kp,kd=entry.flat_target(r,cmd)
            elif entry.switch is not None:
                if bound_only:
                    policy.prev=np.clip(policy.prev,lower,upper).astype(np.float32)
                    projected=(r.default+r.action_scale*policy.prev)*rollout.SIGNS
                    change=float(abs(projected-target).max())
                    trip_log['limited_cycles']+=int(change>0.)
                    trip_log['max_projection_rad']=max(trip_log['max_projection_rad'],change)
                    target=projected
                target=entry.stair_target(t,r,target,previous,initial_depth)
        if actor_imu is not None:
            # Last sample of each eight-entry history as actually given to the Actor.
            obs=policy.last_actor_input[0]
            actor_imu.append(np.concatenate((obs[21:24],obs[45:48])))
        if sample_at_60:
            # Validate each consumed frame, including episodes stopped by a guard.
            # Capture on the first 5 ms tick at or beyond a 1/60 s deadline.
            cutoff=max(0., t/50.-delay)
            if (fid!=math.floor(cutoff*depth+1e-9) or
                    abs(ts-math.ceil(fid*hz/depth)/hz)>1e-7):
                raise ValueError('unexpected camera frame or timestamp')
            if t>0:
                ages=trip_log['image_age_ms']
                age=int(round((t/50.-ts)*1000))
                ages[age]=ages.get(age,0)+1
        elif profile==1: assert abs(ts-max(0,(t-1)*.02))<1e-7,(ts,t)
        else: assert -.00001 <= d.time-ts < .034
        if cmd>0:
            cmd_ticks+=1;vsum+=float(velocity[0])
            if arrival is not None:
                flat_ticks+=1; vflat+=float(velocity[0]);vmae+=abs(float(velocity[0])-cmd)
        pstream.append([t,cmd,fid,ts,*velocity,*target,*(entry.walk.raw if entry is not None and entry.flat else policy.prev)])
        commanded=np.clip(target,r.limits.lower,r.limits.upper)
        if operator is not None and (not np.isfinite(target).all() or not np.array_equal(target,commanded)):
            if trip_log is not None and np.isfinite(target).all():
                j=int(np.argmax(abs(commanded-target)))
                trip_log.update(trip_tick=stepcount, trip_joint=rollout.JOINTS[j], trip_limit='target',
                                trip_target=target[j], excess=abs(commanded[j]-target[j]))
            raise RuntimeError('잘못된 관절 목표')
        if issue_test:
            commanded,bad=constrain(commanded,d.qpos[r.qidx],d.qvel[r.vidx],r.limits.lower,r.limits.upper,
                                     r.kp,r.kd,r.limits.effort)
            issued.append(commanded.copy())
            infeasible+=int(bad.sum())
        if rate_test:
            commanded=r.limits.limit_position_commands(target,previous,.02)
            held_targets.append(commanded.copy())
        # A handoff delay test concerns only the incoming stair controller.
        # Keep the outgoing PD gains together with its target until the first
        # new command arrives, including a full one-period delay.
        lag_ticks=int(lag.integers(hz//50+1)) if command_delay and (entry is None or not entry.flat) else 0
        if command_delay:
            delays.append(lag_ticks)
            if entry is not None and entry.flat:
                old_kp,old_kd=kp,kd
            elif getattr(entry,'stamped',False):
                # The old target stays active until delivery. No packet age
                # is visible to the policy or applied before that event.
                commanded=entry.on_delivery(r,commanded,lag_ticks/hz)
        for sub in range(hz//50):
            if operator is not None:
                mujoco.mj_getState(m,d,last_good,state_spec)
            applied=previous if sub<lag_ticks else commanded
            if entry is not None and entry.flat:
                applied=entry.limit(r,applied)
            pk,dk=(old_kp,old_kd) if entry is not None and t==entry.switch and sub<lag_ticks else (kp,kd)
            q,qd=d.qpos[r.qidx],d.qvel[r.vidx]
            effort=pk*(applied-q)-dk*qd
            if brake_ankles is not None and not entry.flat:
                effort[25:]+=brake_ankles(q[25:],qd[25:],r.limits.lower[25:],r.limits.upper[25:])
            d.ctrl[r.motor]=np.clip(effort,r.ctrl_lower,r.ctrl_upper)
            mujoco.mj_step(m,d);stepcount+=1;r.step_counter=stepcount
            root[stepcount-1]=np.r_[d.qpos[:7],d.qvel[:6]]
            q=d.qpos[r.qidx];qd=d.qvel[r.vidx];eff=d.qfrc_actuator[r.vidx]
            trace[stepcount-1,:29]=q;trace[stepcount-1,29:58]=qd;trace[stepcount-1,58:]=eff
            excess=np.stack([np.maximum(lo-q,q-hi),abs(qd)-r.limits.velocity,abs(eff)-r.limits.effort])
            if operator is not None:
                excess[0]=np.maximum(excess[0],np.maximum(r.limits.lower-q,q-r.limits.upper))
                if not np.isfinite(excess).all() or (excess>0).any():
                    kind,axis=np.unravel_index(np.argmax(excess),excess.shape)
                    if trip_log is not None and np.isfinite(excess).all():
                        trip_log.update(trip_tick=stepcount, trip_joint=rollout.JOINTS[axis],
                                        trip_limit=('angle','speed','torque')[kind], excess=excess[kind,axis],
                                        trip_q=q[axis], trip_dq=qd[axis], trip_torque=eff[axis],
                                        trip_target=applied[axis])
                    mujoco.mj_setState(m,d,last_good,state_spec)
                    mujoco.mj_forward(m,d)
                    reason=('각도','속도','토크')[kind]
                    raise RuntimeError(f'{stepcount}틱 · {rollout.JOINTS[axis]} {reason} 한계 또는 비정상 값')
            assert np.isfinite(excess).all()
            over=excess>0
            cnt+=over;peak=np.maximum(peak,excess);streak=(streak+1)*over;longest=np.maximum(longest,streak)
            if over[0].any():
                if first_violation is None: first_violation=[d.time,level,arrival is not None]
                if arrival is not None: overflat+=int(over[0].sum())
            knee_min=min(knee_min,q[kneeids[0]],q[kneeids[1]])
            edu_max=max(edu_max,(q-r.limits.upper).max(),(r.limits.lower-q).max())
            if (excess[0].max()>hw['position_trip_immediate_excess_rad'] or streak[0].max()>=hw['position_limit_ticks'] or streak[1:].max()>=hw['torque_speed_limit_ticks']):
                result="guard"
            loads=[0.,0.];land=[0.,0.];hit=outside=False
            for ci,c in enumerate(d.contact):
                a,b=c.geom
                if m.geom_bodyid[a]==0: ge,body,nz=a,m.geom_bodyid[b],c.frame[2]
                elif m.geom_bodyid[b]==0: ge,body,nz=b,m.geom_bodyid[a],-c.frame[2]
                else: continue
                mujoco.mj_contactForce(m,d,ci,force)
                # Contact force in world coordinates on the robot. Contact point velocity
                # uses MuJoCo's pre-integration COM-based spatial velocity.
                sign=1 if ge==a else -1
                w=d.cvel[body]
                rx,ry,rz=c.pos-d.subtree_com[m.body_rootid[body]]
                vx=w[3]+w[1]*rz-w[2]*ry
                vy=w[4]+w[2]*rx-w[0]*rz
                vz=w[5]+w[0]*ry-w[1]*rx
                world=sign*(c.frame.reshape(3,3).T@force[:3])
                contact_extra.append((stepcount,body,ge,force[0],nz,*c.pos,*world,vx,vy,vz,c.dist))
                if result=="guard" or force[0]<=0:continue
                contacts.append((stepcount,body,ge,force[0],nz,*c.pos,level))
                if body not in feet:
                    if trip_log is not None:
                        trip_log.update(trip_tick=stepcount, trip_body=m.body(body).name,
                                        trip_geom=m.geom(ge).name, trip_pos=c.pos.tolist(),
                                        trip_normal_n=force[0], trip_vertical_n=world[2])
                    if operator is not None:
                        mujoco.mj_setState(m,d,last_good,state_spec)
                        mujoco.mj_forward(m,d)
                        raise RuntimeError(f'{stepcount}틱 · 발 이외의 접촉 · {m.body(body).name}')
                    if body in hard:hit=True
                    nm=m.body(body).name
                    if nm.endswith(("_knee_link","_ankle_pitch_link")):
                        side=int(nm.startswith("right_"))
                        if stepcount-caught[side]>round(.10*hz):events.append([stepcount,side,level,nm,m.geom(ge).name,float(force[0])])
                        caught[side]=stepcount
                    if nm not in extra: extra[nm]=[d.time,level,0,0.]
                    extra[nm][2]+=1;extra[nm][3]=max(extra[nm][3],float(force[0]))
                    continue
                if ge==floor:outside=True
                if nz<.95:continue
                if ge==tid[level]:loads[feet[body]]+=force[0]
                if ge==landing:land[feet[body]]+=force[0]
            if result=="guard":break
            if entry is not None and entry.flat:
                entry.support(r,contacts,stepcount,feet,weight)
            # Contacts refer to the integrated step. Refresh body positions at its end.
            mujoco.mj_kinematics(m,d)
            x,y,z=d.xpos[r.torso];last_x=float(x);max_x=max(max_x,last_x)
            upright=d.xmat[r.torso,8]
            poses[stepcount-1]=[x,y,z,upright,*d.xpos[r.feet[0]],*d.xpos[r.feet[1]],*loads,*land]
            if outside or any(not (0.<=d.xpos[b,0]<=r.truth['landing_end_x_m'] and abs(d.xpos[b,1])<.65) for b in [r.torso]+r.feet):
                result='exit';break
            h=0 if x<1 else min(n,1+int((x-1)/go))
            floor_z=rise*(h if di=='UP' else n-h)
            if upright<.5 or z<floor_z+.4: result='fall';break
            if hit:result='body';break
            if level<n:
                dwell=dwell+1 if max(loads)>=.35*weight else 0
                if dwell>=round(.04*hz):
                    level+=1;dwell=0;passed_at.append(d.time)
                    if level==n:endseq=d.time
            if level==n and arrival is None and x>=r.truth['finish_x_m'] and max(land)>=.1*weight:
                arrival=d.time;origin=float(x)
            if arrival is not None:
                for j in range(2):both[j]=both[j] or land[j]>=.1*weight
                if all(both) and x>=origin+landing_distance and max(land)>=.1*weight and upright>=.8:
                    mujoco.mj_forward(m,d)
                    mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_XBODY,r.torso,vel,0)
                    checked_vx.append([stepcount,float(vel[3])])
                    if vel[3]>0:result='complete';break
            if r.camera.exposure_due(d.time):
                mujoco.mj_fwdPosition(m,d);r.camera.update(m,d,r.torso,step_idx=stepcount)
        previous=applied if entry is not None and entry.flat else commanded
        if result:break
        mujoco.mj_forward(m,d)
    record=dict(id=baseid,mode=mode,checked_vx=checked_vx,events=events,weight_n=weight_n,initial_y_m=ep['initial_y_m'],dist=ep['dist_to_first_step_m'],model=model,profile=profile,di=di,index=index,seed=seed,speed=speed,rise=rise,go=go,n=n,
       duration=d.time,hz=hz,depth=depth,delay=delay,steps=stepcount,level=level,seq=endseq,arrive=arrival,
       origin=origin,flat_m=None if origin is None else last_x-origin,both=list(map(bool,both)),x=last_x,max_x=max_x,
       outcome=result or 'timeout',cmd_ticks=cmd_ticks,vsum=vsum,flat_ticks=flat_ticks,vflat=vflat,vmae=vmae,
       count=cnt.sum(axis=1).tolist(),peaks=peak.max(axis=1).tolist(),longest=longest.max(axis=1).tolist(),
       joints={name:[int(cnt[0,i]),float(peak[0,i])] for i,name in enumerate(rollout.JOINTS) if cnt[0,i]},
       knee_min=float(knee_min),edu_max=float(edu_max),first_violation=first_violation,overflat=overflat,passed=passed_at,
       contact=extra,frames=r.camera.frames_captured,pt=fingerprint)


    if recipe.is_file():
        record["feedback_error"]=feedback_error
    if command_delay:
        record["control_delay_ticks"]=delays
    extra_arrays={} if preproject is None else dict(preproject=np.asarray(preproject))
    if issue_test:
        record['target_limiter']='pd-at-issue'
        record['infeasible_axes']=infeasible
        extra_arrays.update(initial_pd=initial_pd,issued_targets=np.asarray(issued))
    if startup is not None:
        assert len(images)==3
        record['startup']='median-three-exposures'
        extra_arrays['startup_images']=np.stack(images)
    if rate_test:
        record['target_limiter']='position-and-slew'
        extra_arrays['rate_targets']=np.asarray(held_targets)
    if replay is not None:
        assert recipe.is_file() and replay and model.startswith('gpu1_f200b_')
        keys=('decision','body','depth','joint','context','mean','action')
        extra_arrays.update({'sample_'+key:np.asarray(items) for key,items in zip(keys,zip(*replay))})
    if actor_imu is not None:
        extra_arrays["actor_imu"]=np.asarray(actor_imu)
    np.savez_compressed(path,**extra_arrays,root=root[:stepcount],
        contact_extra=np.asarray(contact_extra,dtype=np.float64).reshape(-1,15),state=trace[:stepcount],pose=poses[:stepcount],
        control=np.asarray(pstream,dtype=np.float64),contacts=np.asarray(contacts,dtype=np.float64).reshape(-1,9),
        joint_names=np.array(rollout.JOINTS),body_names=np.array([m.body(i).name for i in range(m.nbody)]),
        geom_names=np.array([m.geom(i).name for i in range(m.ngeom)]),bounds=np.stack((lo,hi,r.limits.lower,r.limits.upper,r.limits.velocity,r.limits.effort)),
        record=json.dumps(record,separators=(',',':'),allow_nan=False))
    record['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    return record

def make(mode):
    g=int(mode[3])
    for i in range(1,101):
        for di in ('UP','DOWN'):
            yield mode,di,i,.50,.18,.29,10,g
if __name__=='__main__':
    mode=sys.argv[1]
    tests=list(make(mode));assert len(set(tests))==len(tests)>0
    folder=Path('output')/mode
    folder.mkdir(parents=True,exist_ok=True)
    print(mode,len(tests),time.ctime(),flush=True)
    with open('output/'+mode+'.jsonl','x') as f,mp.get_context("fork").Pool(int(sys.argv[2])) as pool:
        for i,row in enumerate(pool.imap_unordered(trial,tests),1):
            print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f,flush=True)
            if i%50==0 or mode=='smoke' or i==len(tests):print(i,row['id'],row['level'],row['outcome'],time.ctime(),flush=True)
