"""Fixed-panel, headless local PhysX check. Never opens a trainer or modifies its state."""
import sys, os, hashlib, json, time, traceback
from pathlib import Path
args=sys.argv[1:]
sys.argv=sys.argv[:1]
sys.path.insert(0,str(Path('physx/code').resolve()))
out=Path('physx')/args[0]
model=args[1]
pairs=int(args[2])
start=int(args[3])
horizon=int(args[4])
use_rtx="rtx" in args[5:]
def write(name,v):
    (out/name).write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def execute():
    import torch, numpy as np
    from simulation.isaaclab.stair_smoke import USD
    from simulation.isaaclab.prepare_usd import LAYERS
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_sequential import panel,SequentialTracker
    from simulation.isaaclab.stair_vector_depth import VectorStairInputs,VectorStairDepth
    from simulation.isaaclab.stair_vector_env import StairVectorEnv,DT,POLICY_TICKS
    for name,digest in LAYERS.items():
        assert sha(USD.parent/name)==digest,name
    assert DT==.005 and POLICY_TICKS==4
    torch.set_num_threads(1)
    torch.manual_seed(6771036)
    MODEL=Path('/workspace/stair-model')
    courses=panel(1,pairs*2)
    fitting='fit' in args[5:]
    if fitting:
        assert len(args)==8 and args[5]=='fit' and not use_rtx and args[7].isidentifier()
        eps=[dict(episode_id='setup'+str(i),initial_pelvis_x_m=.45,initial_y_m=0.) for i in range(2*pairs)]
    else:
        matrix=json.loads(Path('source/matrix_50.json').read_text())['episodes']
        eps=[next(ep for ep in matrix if ep['index']==start+k//2 and ep['direction'].lower()==c.kind)
             for k,c in enumerate(courses)]
    print('CHECK',USD,courses[0].truth,courses[1].truth,flush=True)
    for c in courses:
        assert len(c.boxes)==12 and abs(c.truth['landing_end_x_m']-6.40)<1.e-6
    cfg=load_config(MODEL)
    def camera_factory(cfg,n,dev):
        if use_rtx:
            return VectorStairDepth(n,cfg,dev)
        from isaac_stereo import RaycastStereo
        return RaycastStereo(n,cfg,dev,courses)
    env=StairVectorEnv(courses,cfg,USD,'cuda:0',tracker_factory=SequentialTracker,
                       camera_factory=camera_factory)
    if not use_rtx:env.camera.env=env
    print('CHECK robot',env.robot_prim_path,env.robot.data.default_root_state[:2],flush=True)
    env.joints.verify_axes(env.robot,env.sim,env.stage,env.robot_prim_path)
    hw=json.loads(Path('boundary/gpu1_u1000/after1/hardware.json').read_text())
    contract=env.joints.contract()
    write('contract.json',contract)
    diffs=[k for k,v in contract.items() if v!=hw.get(k)]
    print('CHECK hw diffs',diffs,'dynamics',contract['dynamics'],'expected',hw['dynamics'])
    assert not diffs,diffs
    assert abs(env.sim.get_physics_dt()-.005)<1.e-8
    policy=VectorStairInputs(MODEL,len(eps),'cuda:0')
    root0=env.robot.data.default_root_state[:,0].tolist()
    deltas=[dict(x_m=ep['initial_pelvis_x_m']-x,y_m=ep['initial_y_m'],yaw_rad=0.) for ep,x in zip(eps,root0)]
    assert env.domain is None
    env.evaluation_identity=None
    env.reset(reset_deltas=deltas)
    for i,ep in enumerate(eps):
        assert abs(float(env.state['root'][i,0])-ep['initial_pelvis_x_m'])<1.e-5
        assert abs(float(env.state['root'][i,1]-env.lanes_t[i])-ep['initial_y_m'])<1.e-5
    policy.capture_lanes(env,0)
    print('CHECK initial',env.state['root'][:2],env.terrain_sensor_links,env.contact_views[0][:2],flush=True)
    meta=dict(rtx=use_rtx,robot=contract,indices=[ep['episode_id'] for ep in eps],lanes=env.lanes_t.tolist(),elevation=env.lane_z_t.tolist(),
              dt=DT,substeps=POLICY_TICKS,boxes=[c.boxes for c in courses[:2]],model=model,
              links=env.terrain_sensor_links,start=[c.command_start_s for c in courses],mass=env.all_masses.tolist() if hasattr(env.all_masses,'tolist') else env.all_masses,
              root=env.state['root'].tolist(),initial_q=env.state['q'].tolist(),usd=LAYERS,material=env.view.get_material_properties().cpu().tolist(),
              terrain=[(s,idx) for s,idx,_ in env.contact_views])
    from pxr import UsdGeom,Usd,UsdPhysics,Gf
    shape={}
    xf=UsdGeom.XformCache()
    for link,paths in env.terrain_collision_inventory.items():
        if not any(k in link for k in ('knee','hip_yaw','ankle')):continue
        base=env.stage.GetPrimAtPath(env.robot_prim_path+'/'+link)
        for rel in paths:
            prim=env.stage.GetPrimAtPath(env.robot_prim_path+'/'+rel)
            pose=xf.GetLocalToWorldTransform(prim)*xf.GetLocalToWorldTransform(base).GetInverse()
            attrs={a.GetName():str(a.Get()) for a in prim.GetAttributes() if a.GetName() in ('radius','height','axis','size','extent','physics:approximation','physxCollision:contactOffset','physxCollision:restOffset')}
            shape[rel]=dict(kind=str(prim.GetTypeName()),xform=np.array(pose).tolist(),attrs=attrs)
            if prim.GetTypeName()=='Mesh':
                verts=UsdGeom.Mesh(prim).GetPointsAttr().Get()
                xyz=np.array([pose.Transform(Gf.Vec3d(*v)) for v in verts])
                shape[rel].update(n=len(xyz),bounds=[xyz.min(0).tolist(),xyz.max(0).tolist()])
    meta['shapes']=shape
    write('meta.json',meta)
    if fitting:
        from fit import train
        train(env,policy,model,out,horizon,meta,hw,start,int(args[6]),args[7])
    elif horizon:
        from local_loop import simulate
        simulate(env,policy,model,out,horizon,args[5:])
    else:
        b,d=policy.observe(0,**env.observe(torch.zeros(len(eps),3,device='cuda:0')))
        print('CHECK ready',b.shape,d.shape,d.mean((1,2,3)).tolist(),policy.depth_frame_ids[-1])
        import onnxruntime as ort
        root=Path('pilots')/model/model
        for path in [root/'exported/0-depth_encoder.onnx',root/'exported/actor.onnx',root/'feedback.onnx']:
            m=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
            print('CHECK model',path,[(x.name,x.shape,x.type) for x in m.get_inputs()])
    write('end.json',dict(model=model,horizon=horizon,success=True))
from isaaclab.app import AppLauncher
launcher=AppLauncher(headless=True, enable_cameras=use_rtx, device="cuda:0",kit_args="--/log/file="+str(out.resolve())+"/kit.log")
app=launcher.app
print("CHECK launcher online",flush=True)
try:
    execute()
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    raise
finally:
    app.close(skip_cleanup=True)
