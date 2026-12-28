"""Local, isolated on-policy adaptation. Source trainers and their files are never modified."""
import hashlib
import json
from pathlib import Path
import shutil
from time import monotonic,sleep

import torch


def learner_source():
    files = ['physx/ppo_batch.py','physx/ppo_batch.sh','physx/local_adapt.py',
             'physx/observed_feedback.py','physx/isaac_stereo.py','export_residual.py','residual.py']
    return {k:hashlib.sha256((Path('code')/k).read_bytes()).hexdigest() for k in files}


def native_step(h,net,critic,scale,opt,ref,batch):
    # The minibatch permutation must also permute the two observed history statistics.
    batch['body_history'] = torch.cat((batch['body_history'],net.take(h.STEPS_PER_UPDATE)),1)

    def official(body,depth):
        return ref(body[:,:768],depth)

    official.anchor_log_std = ref.anchor_log_std
    token = h.before_update(net.backbone,scale,opt,ref)
    for attempt in range(3):
        try:
            stats = h.ppo_update(net,critic,scale,opt,batch,
                                 official_reference=official,anchor_coef=h.ANCHOR_COEF)
            break
        except h.PPOUpdateRejected:
            if attempt==2:
                raise
            torch.rand((),device=scale.device)
    h.after_update(token,net.backbone,scale,opt,ref,stats)
    assert stats['optimizer_steps']==20 and 0<=stats['post_update_exact_kl']<=h.mix.TARGET_KL
    assert stats['pre_update_log_prob_max_abs_error']<=3.e-4
    assert not stats['actor_unchanged'] and not stats['critic_only']
    state = [x for p in opt.state for x in (p,*opt.state[p].values())]
    assert len(opt.state)==23 and all(torch.isfinite(x).all().item() for x in state)
    return dict(stats,ppo_attempts=attempt+1)


class Episodes:
    """Keep the running reward over window boundaries without treating a cut as a reset."""
    def __init__(self,n):
        self.running = [0.]*n
        self.count = [0]*n

    def finish(self,batch):
        n = len(self.running)
        fields = [batch[k].detach().cpu().reshape(-1,n).tolist()
                  for k in ('reward','reason','episode_tick','terminal_tick')]
        results = []
        for i,rows in enumerate(zip(*fields,strict=True)):
            for lane,(reward,reason,age,tick) in enumerate(zip(*rows,strict=True)):
                if age==0:
                    assert self.running[lane]==0.
                    self.count[lane] += 1
                self.running[lane] += reward
                if reason:
                    results.append(dict(lane=lane,number=self.count[lane],decision=i,
                                        reason=int(reason),ticks=int(tick),reward=self.running[lane]))
                    self.running[lane] = 0.
        return results


def train(out,h,info,collector,net,critic,scale,opt,ref,previous,parent,rng):
    # Keep the frozen feedback parameter-free, and anchor to the unchanged public policy.
    assert len(set(net.parameters()))==len(opt.param_groups[0]['params'])==16
    assert set(net.parameters())==set(opt.param_groups[0]['params'])
    assert info['test']['feedback']=='gpu1_physxfit_200' and net.digest==info['test']['feedback_sha256']
    assert previous['update']>=346 and info['lanes']==56 and info['steps']==h.STEPS_PER_UPDATE
    assert info['seed']==41873 and h.course_config()==info['config']
    sources = learner_source()
    courses = dict(info['config'],lanes=56,direction_lanes={'up':28,'down':28},
                   joint_angle_noise_rad=.01,depth_render=info['local_depth'])
    hist = Episodes(info['lanes'])
    index = previous['update']
    elapsed = previous.get('local_seconds',0.)
    trace = dict(source_sha256=info['source'],local_files=sources,feedback_sha256=net.digest,
                 original_checkpoint=info['checkpoint'],seed=info['seed'],run_id='local-f200b')
    if index>346:
        assert all(previous[k]==v for k,v in trace.items())
    print('LOCAL ON-POLICY',index-346,parent,net.digest,flush=True)
    while True:
        while shutil.disk_usage(out).free<24*1024**3:
            print('Local learner waiting for verified offload',flush=True)
            sleep(600)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        batch,meta = collector.collect(critic,scale,net,steps=h.STEPS_PER_UPDATE)
        assert meta['transitions']==info['lanes']*420 and meta['engine_ticks']==1680
        for key in ('raw_action','value','old_log_prob','next_value','advantage','returns','reward'):
            assert torch.isfinite(batch[key]).all()
        total = batch['reward'].double().sum().item()
        error = abs(total-sum(meta['reward_sums'].values()))
        assert error<1.e-4*info['lanes']
        ends = hist.finish(batch)
        assert len(ends)==sum(meta['outcomes'].values())
        then = monotonic()
        stats = native_step(h,net,critic,scale,opt,ref,batch)
        torch.cuda.synchronize()
        seconds = monotonic()-start
        elapsed += seconds
        index += 1
        record = dict(**trace,**stats,**meta,update=index,local_update=index-346,
                      local_seconds=elapsed,seconds=seconds,collection_seconds=then-start,
                      ppo_seconds=seconds-(then-start),transitions_per_second=meta['transitions']/seconds,
                      previous_checkpoint=parent,critic_hash=h.actor_digest(critic.state_dict()),
                      peak_torch_mib=torch.cuda.max_memory_allocated()//2**20,
                      episode_ends=ends,courses=courses,recovery=True,
                      material_hash=info['material_hash'],material_offset=info['material_offset'],
                      reward_per_lane_window=total/info['lanes'],reward_sum_abs_error=error,
                      joint_rng=json.dumps(rng.bit_generator.state),session_start=previous['update'])
        del batch
        parent = h.save_checkpoint(out,record,net.backbone,critic,scale,opt,collector.policy)
        for ext in ('pt','json','sha256'):
            (out/f'update-{index:06}.{ext}').chmod(0o644)
        print('ACCEPTED',index-346,parent,round(seconds,2),stats['post_update_exact_kl'],
              stats['mean_action_std'],meta['outcomes'],flush=True)
