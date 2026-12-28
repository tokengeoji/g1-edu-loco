"""Collect decision batches from an immutable PPO checkpoint in a fresh local process."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from restore_probe import source_hash


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class Capture:
    """Delegate to the native reducer and keep the observations at every attempted tick."""
    def __init__(self, physics):
        self.sim = physics
        self.reducer = physics.contacts
        self.rows = defaultdict(list)
        self.points = []

    def __getattr__(self, name):
        return getattr(self.reducer, name)

    def read(self, before, candidate, hardware_failed=None, *, sample=False):
        from local_loop import contacts, host
        env = self.sim.env
        values = self.reducer.read(before, candidate, hardware_failed, sample=sample)
        loads, speed, floor, impact = values
        sub = (env.tick-1) % 4
        assert sample == (sub == 0)
        applied = torch.where(sub < env.delay_ticks, env.old_target, env.previous_target)
        expected = env.joints.kp*(applied-before['q'])-env.joints.kd*before['dq']
        extra = dict(active=env.active_t, applied=applied, requested=expected, failed=hardware_failed,
                     tick=env.tick, delay=env.delay_ticks, weight=self.sim.gpu_tracker.weight,
                     before_velocity=before['torso_vel'],dwell=self.sim.gpu_tracker.dwell,
                     progress=self.sim.gpu_tracker.level, destination=self.sim.gpu_tracker.destination,
                     pitch_pose=env.robot.data.body_link_pose_w[:,self.sim.pitch_ids],
                     knee=self.reducer.knee_hits, load=loads, speed_force=speed, floor=floor, impact=impact)
        for k, v in {**candidate, **extra}.items():
            self.rows[k].append(host(v).copy())
        self.points.extend(contacts(env,env.tick,host(env.active_t)))
        return values

    def flush(self, path):
        np.savez_compressed(path, contacts=np.asarray(self.points, dtype=np.float64).reshape(-1,13),
                            **{k:np.stack(v) for k,v in self.rows.items()})
        self.rows.clear()
        self.points.clear()


def pack_decisions(path,batch):
    """Each 8-frame history reuses depth frames. Save each distinct bit pattern once."""
    a = {k:v.cpu().numpy() for k,v in batch.items() if torch.is_tensor(v) and k!='body_history'}
    x = np.ascontiguousarray(a.pop('depth_history'))
    byte_rows = x.reshape(-1,18*32).view(np.dtype((np.void,18*32*x.dtype.itemsize))).ravel()
    _,sel,idx = np.unique(byte_rows,return_index=True,return_inverse=True)
    frames = x.reshape(-1,18,32)[sel]
    ids = idx.astype(np.int32).reshape(x.shape[:2])
    assert frames[ids].tobytes()==x.tobytes()
    np.savez_compressed(path,**a,depth_frames=frames,depth_index=ids)


def materials(h, env, offset):
    # A subset of the original 288-lane startup draw, with its original seed.
    rng = torch.Generator(device='cpu').manual_seed(h.SEED)
    buckets = torch.rand((64,3),generator=rng)*torch.tensor([1.3,1.3,.45])+torch.tensor([.3,.3,.05])
    buckets[:,1] = torch.minimum(buckets[:,1],buckets[:,0])
    full = buckets[torch.randint(64,(h.LANES,env.view.max_shapes),generator=rng)]
    selected = full[offset:offset+env.count]
    env.view.set_material_properties(selected.contiguous(), torch.arange(env.count,dtype=torch.int32))
    env.sim.forward()
    env.paper_mu = env.view.get_material_properties().cpu()
    torch.testing.assert_close(env.paper_mu,selected,atol=1.e-6,rtol=0)
    return hashlib.sha256(full.numpy().tobytes()).hexdigest()


def run(out, m, windows, seed):
    from simulation.isaaclab import stair_hiking as h
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_smoke import USD
    from simulation.isaaclab.prepare_usd import LAYERS
    from simulation.isaaclab.stair_vector_depth import VectorStairInputs
    from simulation.isaaclab.stair_vector_env import StairVectorEnv, DT, POLICY_TICKS
    from simulation.isaaclab.stair_sequential_collect import SequentialCollector
    from simulation.isaaclab.stair_sequential_physics import SequentialPhysics
    from isaac_stereo import RaycastStereo
    assert DT == .005 and POLICY_TICKS == 4 and h.SETTINGS == m['courses']['env']
    for name,digest in LAYERS.items():
        assert sha(USD.parent/name)==digest
    lanes = 14
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    courses = h.panel(1,lanes)
    obs = VectorStairInputs(h.MODEL,lanes,'cuda:0')
    actor = h.StairMeanPolicy(h.MODEL).cuda()
    saved = torch.load('input.pt',map_location='cpu',weights_only=True)
    assert saved['metrics']['update'] == m['update']
    critic, scale, opt, ref, previous = h.state_from_release(actor,m,saved)
    env = StairVectorEnv(courses,load_config(h.MODEL),USD,'cuda:0',tracker_factory=h.SequentialTracker,
                         camera_factory=lambda cfg,n,dev:RaycastStereo(n,cfg,dev,courses))
    env.camera.env = env
    env.joints.verify_axes(env.robot,env.sim,env.stage,env.robot_prim_path)
    contract = env.joints.contract()
    hw = json.loads(Path('hardware.json').read_text())
    assert all(hw.get(k)==v for k,v in contract.items())
    offset = ((seed-h.SEED) % (h.LANES//lanes))*lanes
    material_hash = materials(h,env,offset)
    env.recovery,env.friction_mode,env.uniform_check = True,'mix',True
    physics = SequentialPhysics(env)
    capture = Capture(physics)
    physics.contacts = capture
    collector = SequentialCollector(physics,obs)
    h.restore_rng(saved,scale.device)
    if seed != h.SEED:
        torch.manual_seed(seed)
    collector.reset(seed,3*(m['update']+1),sensor_state=saved if seed==h.SEED else None)
    info = dict(update=m['update'],seed=seed,lanes=lanes,steps=420,checkpoint=m['checkpoint_sha256'],
                source=m['source_sha256'],config=m['courses'],material_offset=offset,local_depth='stereo mesh raycast',
                directions=[c.kind for c in courses],material_hash=material_hash,usd=LAYERS,
                links=env.terrain_sensor_links,terrain=[(s,i) for s,i,_ in env.contact_views],
                lanes_y=env.lanes_t.tolist(),lanes_z=env.lane_z_t.tolist(),joints=env.joints.names,
                windows=[])
    print('READY local training data collector',m['update'],lanes,seed,flush=True)
    for i in range(windows):
        batch, raw = collector.collect(critic,scale,actor,steps=420)
        assert raw['transitions']==lanes*420 and raw['engine_ticks']==1680
        assert abs(batch['reward'].double().sum().item()-sum(raw['reward_sums'].values()))<1e-4*lanes
        assert torch.isfinite(batch['advantage']).all()
        ticks, data = [out/f'{key}{i}.npz' for key in ('ticks','batch')]
        capture.flush(ticks)
        pack_decisions(data,batch)
        info['windows'].append(dict(index=i,raw=raw,ticks=sha(ticks),batch=sha(data)))
        print('COLLECTED',i,raw['outcomes'],flush=True)
    save(out/'sample.json',info)


if __name__=='__main__':
    count,seed = map(int,sys.argv[1:])
    sys.argv=sys.argv[:1]
    out = Path('output')
    m = json.loads(Path('input.json').read_text())
    assert sha(Path('input.pt')) == m['checkpoint_sha256']
    assert source_hash(Path('physx/code'))[1] == m['source_sha256']
    assert set(m['courses']['env']) == {'G1_STAIR_'+k for k in ('DOMAIN_PROFILE','LANE_LAYOUT','OBS_NOISE',
                                                              'CRITIC_CONTEXT','TARGET_LIMIT')}
    os.environ.update(m['courses']['env'])
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True,enable_cameras=False,device='cuda:0',
                           kit_args='--/log/file='+str(out.resolve())+'/kit.log')
    try:
        run(out,m,count,seed)
    finally:
        launcher.app.close(skip_cleanup=True)
