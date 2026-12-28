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


def local_step(arm,m,h,actor,critic,scale,opt,ref,out):
    """Single isolated update from two previously captured rollouts, each cut at 420 decisions."""
    assert (m['update']==346 and arm=='parent') or (m['update']==1250 and arm in ('parent','pooled','by_direction','rate','half'))
    info = dict(arm=arm,parent=m['checkpoint_sha256'],minibatch_seed=427011)
    if arm!='parent':
        from ppo_direction import load_window, normalize
        source = 'ch' if arm in ('rate','half') else 'ab'
        windows = [load_window(Path('physx')/('roll_u1250'+d),i,m) for i in (0,1) for d in source]
        expected = [31003,31004] if source=='ch' else [31001,31002]
        assert [w[2]['seed'] for w in windows]==expected*2
        if arm=='half':
            opt.param_groups[0]['lr'] *= .5
        # Keep the original 14-lane likelihood replay shape and the original per-window GAE.
        z = {k:torch.cat([w[0][k] for w in windows]) for k in windows[0][0]
             if torch.is_tensor(windows[0][0][k]) and k!='body_history'}
        z['body_history'] = z['critic_input'][:,:768]
        masks = {d:torch.cat([w[1][d] for w in windows]) for d in ('up','down')}
        # Two independently reset sequences cannot be treated as one continuous clock.
        # Replay with the original 14-lane shape only to verify the pre-update likelihood.
        from simulation.isaaclab.stair_train import distribution
        with torch.no_grad():
            for window,_,_ in windows:
                logits = [distribution(actor,scale,window,slice(t,t+14)).log_prob(window['raw_action'][t:t+14])
                          for t in range(0,len(window['reward']),14)]
                torch.testing.assert_close(torch.cat(logits),window['old_log_prob'],rtol=0.,atol=3.e-4)
        if arm=='by_direction':
            z['advantage'] = normalize(z['advantage'],masks,True)
        torch.manual_seed(info['minibatch_seed'])
        stats = h.ppo_update(actor,critic,scale,opt,z,official_reference=ref,anchor_coef=h.ANCHOR_COEF)
        assert stats['optimizer_steps']==20 and stats['post_update_exact_kl']<=m['target_kl']
        info['stats'] = {key:stats[key] for key in (
            'optimizer_steps','pre_update_log_prob_max_abs_error','mean_action_std','post_update_exact_kl',
            'ratio_clip_fraction','learning_rate','critic_lr','policy_loss','value_loss','entropy')}
        if source=='ch':
            info['input_seeds'] = expected
            info['stats'].update(accepted_log_std_lr=stats['accepted_log_std_lr'],
                                 proposed_policy_lr=stats['proposed_policy_lr'])
        info['retries'] = len(stats['rejected_ppo_candidates'])
        info['decisions'] = len(z['reward'])
        assert info['decisions']==23520
    info.update(actor=h.actor_digest(actor.state_dict()),critic=h.actor_digest(critic.state_dict()),
                scale=h._scale_hash(scale))
    return info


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
    adapt = os.environ.get('G1_ADAPT')=='f200b'
    lanes = 56 if adapt else 14
    if adapt:
        torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    courses = h.panel(1,lanes)
    arm = os.environ.get('G1_PPO_ARM')
    noisy = arm in ('early_noise','latest_noise')
    original = m
    if noisy:
        # Dedicated generator. Do not advance action, delay, domain or native sensor RNG streams.
        class AngleInputs(VectorStairInputs):
            def observe(self,tick,angular,gravity,command,q_rel,dq):
                eps = joint_rng.uniform(-.01,.01,tuple(q_rel.shape))
                q_rel = q_rel+q_rel.new_tensor(eps)
                return super().observe(tick,angular,gravity,command,q_rel,dq)

        joint_rng = np.random.default_rng(71000+seed)
        obs = AngleInputs(h.MODEL,lanes,'cuda:0')
    else:
        obs = VectorStairInputs(h.MODEL,lanes,'cuda:0')
    actor = h.StairMeanPolicy(h.MODEL).cuda()
    selected = 'early.pt' if arm in ('early','early_noise') else 'input.pt'
    saved = torch.load(selected,map_location='cpu',weights_only=True)
    if selected=='early.pt':
        digest = sha(Path(selected))
        assert digest=='8cb6d411c41db75a2263ee070162842b734aed4044499f8f46648480d06cbc34'
        prior = saved['metrics']
        assert prior['update']==346
        assert all(prior[k]==m[k] for k in ('init_sha256','anchor_hash','target_kl'))
        assert 'leg_collision' not in prior['courses']
        assert dict(prior['courses'],leg_collision=h.LEG_RULE)==m['courses']
        assert h.LEG_RULE['per_event']==-.5 and h.LEG_RULE['rearm_s']==.1
        m = dict(m,update=346,checkpoint_sha256=digest)
    assert saved['metrics']['update'] == m['update']
    parent = m['checkpoint_sha256']
    resume = os.environ.get('G1_ADAPT_RESUME')
    if resume:
        assert adapt and sha(Path('resume.pt'))==resume
        saved = torch.load('resume.pt',map_location='cpu',weights_only=True)
        assert saved['metrics']['run_id']=='local-f200b' and saved['metrics']['update']>346
        joint_rng.bit_generator.state = json.loads(saved['metrics']['joint_rng'])
        parent = resume
    critic, scale, opt, ref, previous = h.state_from_release(actor,m,saved)
    if arm:
        test = local_step('parent' if arm in ('heading','early','early_noise','latest_noise') else arm,
                          m,h,actor,critic,scale,opt,ref,out)
        if arm in ('early','early_noise','latest_noise'):
            test.update(arm=arm,checkpoint_source=saved['metrics']['source_sha256'],
                        sensor_halfwidth_rad=.01 if noisy else 0.,joint_seed=71000+seed if noisy else None,
                        adam_steps=[int(opt.state[g['params'][0]]['step']) for g in opt.param_groups])
            assert len(opt.state)==23 and all(int(opt.state[p]['step'])==s for g,s in
                zip(opt.param_groups,test['adam_steps'],strict=True) for p in g['params'])
        feedback = os.environ.get('G1_FEEDBACK')
        if feedback:
            from observed_feedback import ObservedFeedback
            assert arm=='early_noise'
            actor = ObservedFeedback(actor,Path('pilots')/feedback).cuda().eval()
            test.update(feedback=feedback,feedback_sha256=actor.digest)
        if arm=='heading':
            from heading import Heading
            actor = Heading(actor)
            test['arm'] = arm
        if ((seed==31003 and arm in ('pooled','by_direction')) or
                (seed==31005 and arm in ('rate','half'))):
            torch.save(dict(step=test,mean_policy=actor.state_dict(),critic=critic.state_dict(),
                            log_std=scale.detach(),optimizer=opt.state_dict()),out/'probe.pt')
        print('UPDATED',test,flush=True)
        torch.cuda.empty_cache()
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
    if not adapt:
        capture = Capture(physics)
        physics.contacts = capture
    collector = SequentialCollector(physics,obs)
    h.restore_rng(saved,scale.device)
    if seed != h.SEED and not resume:
        torch.manual_seed(seed)
    first = previous['update'] if adapt else original['update']
    collector.reset(seed,3*(first+1),sensor_state=saved if seed==h.SEED or resume else None)
    info = dict(update=m['update'],seed=seed,lanes=lanes,steps=420,checkpoint=m['checkpoint_sha256'],
                source=m['source_sha256'],config=m['courses'],material_offset=offset,local_depth='stereo mesh raycast',
                directions=[c.kind for c in courses],material_hash=material_hash,usd=LAYERS,
                links=env.terrain_sensor_links,terrain=[(s,i) for s,i,_ in env.contact_views],
                lanes_y=env.lanes_t.tolist(),lanes_z=env.lane_z_t.tolist(),joints=env.joints.names,
                windows=[])
    if arm:
        info['test'] = test
        info['initial'] = {k:env.state[k].tolist() for k in ('q','dq','root')}
        info['initial']['speeds'] = env.speed_t.tolist()
    print('READY local training data collector',m['update'],lanes,seed,flush=True)
    if adapt:
        from local_adapt import train
        save(out/'sample.json',info)
        return train(out,h,info,collector,actor,critic,scale,opt,ref,previous,parent,joint_rng)
    for i in range(windows):
        batch, raw = collector.collect(critic,scale,actor,steps=420)
        assert raw['transitions']==lanes*420 and raw['engine_ticks']==1680
        assert abs(batch['reward'].double().sum().item()-sum(raw['reward_sums'].values()))<1e-4*lanes
        assert torch.isfinite(batch['advantage']).all()
        ticks, data = [out/f'{key}{i}.npz' for key in ('ticks','batch')]
        capture.flush(ticks)
        if arm and feedback:
            batch['feedback_memory'] = actor.take(420)
        if arm=='heading':
            batch['yaw_command'] = actor.take(420)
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
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        launcher.app.close(skip_cleanup=True)
