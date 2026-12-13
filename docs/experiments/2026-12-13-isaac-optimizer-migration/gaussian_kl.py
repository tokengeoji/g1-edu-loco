# Author: Codex (IIC)
"""Decompose full-batch old-to-new Gaussian KL for an accepted native or preserved CPU update."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import kl_divergence

from simulation.isaaclab.stair_train import distribution, ppo_update
from verify_optimizer import restored


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def weights(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def load_batch(path, fields):
    with np.load(path, allow_pickle=False) as data:
        index=int(data["rollout_index"])
        batch={k:torch.from_numpy(data[k]) for k in fields}
    return index,batch


@torch.no_grad()
def decompose(batch, old, new, reported):
    rows=len(batch["body_history"])
    old_actor, _, old_log_std, _ = old
    new_actor, _, new_log_std, _ = new
    old_std=old_log_std.exp()
    new_std=new_log_std.exp()
    assert old_std.shape==new_std.shape==(29,)
    # Use the float32 scales actually handed to Normal, then do stable diagnostics in float64.
    log_ratio=(old_std.double()/new_std.double()).log()
    variance_term=.5*(torch.expm1(2*log_ratio)-2*log_ratio)
    mean_term=torch.zeros(29,dtype=torch.float64)
    native_kls=[]
    max_logprob_error=0.
    for part in torch.arange(rows).split(512):
        before=distribution(old_actor, old_log_std,batch,part)
        after=distribution(new_actor, new_log_std,batch,part)
        mean_term+=((before.mean.double()-after.mean.double()).square()/(2*new_std.double().square())).sum(0)
        native_kls.append(kl_divergence(before,after))
        error=(before.log_prob(batch["raw_action"][part])-batch["old_log_prob"][part]).abs().max().item()
        max_logprob_error=max(max_logprob_error,error)
    mean_term/=rows
    mean=float(mean_term.sum())
    scale=float(variance_term.sum())
    total=mean+scale
    native=torch.cat(native_kls).mean().item()
    assert total>0 and max(abs(total-native),abs(reported-native))<=1e-5
    return dict(
        decisions=rows, joints=29, reduction="Sum all 29 joints then mean across all sealed rollout decisions.",
        formula="KL(old||new) = sum((old_mean-new_mean)^2/(2*new_std^2)) + KL(equal-mean old versus new scales).",
        mean_shift_component=mean,scale_only_component=scale,scale_fraction=scale/total,mean_fraction=mean/total,
        double_precision_sum=total,torch_float32_native_replay_kl=native,stored_accepted_kl=reported,
        abs_difference_vs_torch_float32=abs(total-native),abs_difference_vs_stored=abs(total-reported),
        archive_behavior_logprob_max_abs_cpu_error=max_logprob_error,
        old_mean_action_std=old_std.mean().item(),new_mean_action_std=new_std.mean().item(),
        old_action_std_range=[old_std.min().item(),old_std.max().item()],
        new_action_std_range=[new_std.min().item(),new_std.max().item()],
        per_joint_mean_shift=mean_term.tolist(),per_joint_scale_only=variance_term.tolist(),
    )


def offline(run):
    base=run/"optimizer-migration-v2/offline-verify"
    path=base/"after-one-warmup.pt"
    saved=weights(path)
    model=restored(saved)
    torch.set_rng_state(saved["torch_rng"])
    samples=run/"health-incidents/378968e429da7069a3ed/investigation/optimizer/rollout-310.npz"
    assert digest(samples)=="63099a15b2399c6718ae1f062ebb7e81b2af876ad3b36e430aa4336a23d588e2"
    index,batch=load_batch(samples,("body_history","depth_history","critic_input","raw_action","old_log_prob","value","advantage","returns","slot","episode_tick","terminal"))
    assert index==310
    for remaining in (1,0):
        s=ppo_update(*model,batch)
        assert s["warmup_rollouts_remaining"]==remaining and s["critic_only"]
    # Warm-up never changed the previous Gaussian. Construct it only after replaying the final fit,
    # so creating a scratch model cannot advance the CPU minibatch RNG used for that fit.
    actual=ppo_update(*model,batch)
    reference=json.loads(Path(__file__).with_name("optimizer-checkpoint-proof.json").read_text())["replay"][-1]
    assert reference["post_update_exact_kl"]==actual["post_update_exact_kl"]
    assert reference["rejected_ppo_candidates"]==actual["rejected_ppo_candidates"]
    output=decompose(batch,restored(saved),model,actual["post_update_exact_kl"])
    return dict(scope="Offline fourth replay of PPO310 data, CPU float32, shared minibatch seed 310 after three critic-only fits.",
                samples=str(samples),samples_sha256=digest(samples),warmup_snapshot=str(path),warmup_snapshot_sha256=digest(path),**output)


def live(run):
    folder=run/"optimizer-migration-v2"
    proof=json.loads((folder/"live-optimizer-proof.json").read_text())
    child_seq=proof["backups"]["first_joint"]["sequence"]
    rows={r["checkpoint_sequence"]:r for r in proof["children"]}
    before,after=rows[child_seq-1],rows[child_seq]
    a,b=[Path(x["checkpoint"]) for x in (before,after)]
    assert digest(a)==before["checkpoint_sha256"] and digest(b)==after["checkpoint_sha256"]
    previous,current=weights(a),weights(b)
    samples=folder/f"first-joint-sequence-{child_seq}-samples.npz"
    index,batch=load_batch(samples,("body_history","depth_history","raw_action","old_log_prob"))
    assert index==current["progress"]["rollouts_attempted"]
    assert len(batch["raw_action"])==current["progress"]["transitions"]-previous["progress"]["transitions"]
    output=decompose(batch,restored(previous),restored(current),after["ppo"]["post_update_exact_kl"])
    return dict(scope="CPU scoring of immutable CUDA-trained consecutive models on the complete sealed native joint update batch.",
                run=run.name,update=after["ppo_updates"],sample_rollout_index=index,samples=str(samples),samples_sha256=digest(samples),
                behavior_checkpoint=before["checkpoint_sha256"],accepted_checkpoint=after["checkpoint_sha256"],**output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("offline","live"))
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    result=(offline if args.mode=="offline" else live)(args.run.resolve())
    temp=args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    temp.replace(args.output)
