# Author: Codex (IIC)
"""Verify restored Adam roles against published checkpoints and replay critic warm-up on sealed PPO310 data."""
import argparse
from copy import deepcopy
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import torch

from simulation.isaaclab.stair_ppo_optimizer import (
    MIGRATION_WARMUP, MODE, restore_ppo_optimizer, split_official_optimizer,
)
from simulation.isaaclab.stair_train import StairMeanPolicy, make_critic, ppo_update


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def restored(state):
    net = StairMeanPolicy()
    critic = make_critic("cpu")
    scale = torch.nn.Parameter(state["log_std"].detach().clone())
    net.load_state_dict(state["mean_policy"])
    critic.load_state_dict(state["critic"])
    opt = torch.optim.Adam([*net.parameters(), *critic.parameters(), scale])
    restore_ppo_optimizer(opt, deepcopy(state["optimizer"]), net, critic, scale)
    return net, critic, scale, opt


def moments(model):
    net, critic, scale, opt = model
    params = dict(net.named_parameters())
    params.update({"critic." + k:v for k,v in critic.named_parameters()})
    params["log_std"] = scale
    return {k:{name:sha256(t.detach().contiguous().numpy().tobytes()).hexdigest() for name,t in opt.state[p].items()}
            for k,p in params.items()}


def snapshot(model):
    net, critic, scale, _ = model
    return dict(actor=deepcopy(net.actor.state_dict()), encoder=deepcopy(net.encoder.state_dict()),
                critic=deepcopy(critic.state_dict()), log_std={"log_std":scale.detach().clone()})


def changes(before, after):
    return {group:max((v-before[group][k]).abs().max().item() for k,v in tensors.items())
            for group,tensors in after.items()}


def migrate(path, expected):
    assert file_hash(path) == expected, path
    original = torch.load(path, map_location="cpu", weights_only=True)
    model = restored(original)
    opt = model[-1]
    old_group_count = len(opt.param_groups)
    old_moments = moments(model)
    split_official_optimizer(opt, *model[:3], fresh=False)
    assert old_moments == moments(model)
    assert len(old_moments) == 23 and all({"step","exp_avg","exp_avg_sq"}.issubset(rows) for rows in old_moments.values())
    assert opt.param_groups[0]["warmup_remaining"] == MIGRATION_WARMUP
    return model, original, dict(path=str(path), sha256=expected, old_groups=old_group_count,
        new_roles=[g["role"] for g in opt.param_groups], new_rates=[g["lr"] for g in opt.param_groups],
        exact_adam_state_count=len(old_moments), all_moment_sha256=sha256(json.dumps(old_moments,sort_keys=True).encode()).hexdigest(),
        update=original["progress"]["ppo_updates"], warmup_remaining=opt.param_groups[0]["warmup_remaining"])


def verify(run, scratch):
    run=run.resolve()
    prior=run/"health-incidents/378968e429da7069a3ed/investigation/optimizer"
    rows = []
    for path, expected in [
        (run/"optimizer-migration-v2/checkpoint-319.pt", "f8035af7ca9e1ab9fc77403a8430336826fcf2e5c5acc44c8b5d3b6ca19bb316"),
        (run/"recovery-roadmap/ppo/adaptive-273.pt", "946fca25faa40125d82fc36c467bc9c649bfd1580f4a7273d27df6195f7fe318"),
        (prior/"parent-309.pt", "0e927bebf561b39c4be9d4a8149b498f7c4a33af6aa707b7c6dbcff765c8aeb0"),
    ]:
        model, original, proof = migrate(path, expected)
        rows.append(proof)
    samples=prior/"rollout-310.npz"
    expected="63099a15b2399c6718ae1f062ebb7e81b2af876ad3b36e430aa4336a23d588e2"
    assert file_hash(samples)==expected
    with np.load(samples, allow_pickle=False) as data:
        fields=("body_history","depth_history","critic_input","raw_action","old_log_prob","value","advantage","returns","slot","episode_tick","terminal")
        batch={k:torch.from_numpy(data[k]) for k in fields}
    torch.manual_seed(310)
    steps=[]
    scratch.mkdir(parents=True, exist_ok=True)
    for position in range(1, MIGRATION_WARMUP+2):
        old = snapshot(model)
        stats = ppo_update(*model, batch)
        change=changes(old,snapshot(model))
        net, critic, scale, opt=model
        assert change["critic"]>0
        if position<=MIGRATION_WARMUP:
            assert stats["critic_only"] and all(change[k]==0 for k in ("actor","encoder","log_std"))
            assert stats["post_update_exact_kl"]==0
        else:
            assert not stats["critic_only"] and all(value>0 for value in change.values())
        step=dict(replay_index=position,component_max_abs_change=change,
                  **{k:stats[k] for k in ("critic_only","optimizer_steps","warmup_rollouts_remaining","post_update_exact_kl",
                        "learning_rate","next_learning_rate","critic_lr","accepted_log_std_lr","next_log_std_lr",
                        "min_action_std","max_action_std","rejected_ppo_candidates")})
        if position==1:
            checkpoint=scratch/"after-one-warmup.pt"
            with checkpoint.open("xb") as stream:
                torch.save(dict(mean_policy=net.state_dict(),critic=critic.state_dict(),log_std=scale.detach(),
                    optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=original["cuda_rng"],
                    progress=dict(parent_ppo=309,offline_replay=1,optimizer_schedule=MODE)), stream)
            state=torch.load(checkpoint,map_location="cpu",weights_only=True)
            restored_model=restored(state)
            split_official_optimizer(restored_model[-1],*restored_model[:3],fresh=False)
            assert moments(restored_model)==moments(model)
            assert all(x==0 for x in changes(snapshot(restored_model),snapshot(model)).values())
            assert restored_model[-1].param_groups[0]["warmup_remaining"]==MIGRATION_WARMUP-1
            model=restored_model
            torch.set_rng_state(state["torch_rng"])
            step.update(restored_checkpoint=str(checkpoint), restored_checkpoint_sha256=file_hash(checkpoint))
        steps.append(step)
    return dict(schedule=MODE, migrations=rows, samples=str(samples), samples_sha256=expected,
        decisions=len(batch["returns"]), cpu_minibatch_seed=310, replay=steps,
        scope="Four offline optimizer calls on the same sealed PPO310 batch to test warm-up and resume, without physics recollection.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path,required=True)
    p.add_argument("--scratch",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    result=verify(args.run,args.scratch)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
