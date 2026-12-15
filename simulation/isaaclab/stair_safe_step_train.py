# Author: Codex (IIC)
"""Fit two matched one-update PPO children from a single sealed parent-policy rollout."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from simulation.isaaclab.stair_ppo_optimizer import restore_ppo_optimizer
from simulation.isaaclab.stair_course import GAIT_RULE_ID, POLICY_STEPS
from simulation.isaaclab.stair_first_step_credit import first_riser_deficit, first_step_credit
from simulation.isaaclab.stair_slip import LoadedFootSlip, SAFE_GAIT_RULE_ID
from simulation.isaaclab.stair_train import (
    EPOCHS, MINIBATCHES, LEARNING_RATE, atomic_write, file_digest, make_critic, ppo_update, replace_json,
)
from simulation.policy.training_prep.ppo_rollout import stair_gae
from simulation.policy.training_prep.stair_network import StairMeanPolicy


def analyze_archive(receipt_path, landmarks, *, deficit=False):
    record = json.loads(receipt_path.read_text())
    path = receipt_path.parent / record["dataset"]["path"]
    if record["status"] != "recorded" or file_digest(path) != record["dataset"]["sha256"]:
        raise ValueError("Expected a sealed physics archive with a matching checksum")
    cols = ("slot","accepted_tick","foot_pose","foot_surface_load","forbidden_normal_n","route_exit")
    with np.load(path,allow_pickle=False) as npz:
        data = {k:npz["physics_"+k] for k in cols}
        contacts = {k:npz["contact_"+k] for k in ("slot","accepted_tick","sensor_id","surface_id","points")} if deficit else {}
    events = []
    for lane in record["lanes"]:
        take = data["slot"] == lane["slot"]
        ticks = data["accepted_tick"][take]
        loads = data["foot_surface_load"][take]
        threshold = lane["support"]["support_threshold_n"]
        guard = (data["forbidden_normal_n"][take] > 0) | data["route_exit"][take]
        # Rejected hardware candidates are absent from this accepted-tick stream.
        # An independently unsafe accepted terminal tick cannot also earn support.
        if len(ticks) and lane["outcome"] not in ("complete","collector_cut") and lane.get("rejected_candidate") is None:
            guard[-1] = True
        slip = LoadedFootSlip()
        summed = loads.sum(axis=2,dtype=np.float64)
        for i,(tick,force) in enumerate(zip(ticks,summed)):
            if slip.observe(int(tick),force[:,1],force[:,2],threshold) is not None:
                guard[i:] = True
                break
        if deficit:
            which = contacts["slot"] == lane["slot"]
            event = first_riser_deficit(lane["course_geometry"],ticks,data["foot_pose"][take],landmarks,
                record["surface_names"],contacts["accepted_tick"][which],contacts["sensor_id"][which],
                contacts["surface_id"][which],contacts["points"][which],forbidden=guard)
        else:
            event = first_step_credit(lane["course_geometry"],ticks,data["foot_pose"][take],loads,
                                      record["surface_names"],threshold,landmarks,forbidden=guard)
            event["reward_delta"] = event["bonus"]
        events.append(dict(slot=lane["slot"],course=lane["course"],rise_m=lane["rise_m"],
                           going_m=lane["going_m"],outcome=lane["outcome"],
                           first_slip=slip.witness,**event))
    total = sum(e["reward_delta"] for e in events)
    count = sum(e["reward_delta"] != 0 for e in events)
    summary = dict(archive_sha256=file_digest(receipt_path),dataset_sha256=record["dataset"]["sha256"],
                   checkpoint_sha256=record["checkpoint_sha256"],gait_rule_id=record["gait_rule_id"],
                   sampled_episodes=len(events),nonzero_episodes=count,total_reward_delta=total,lanes=events)
    if deficit:
        summary.update(reward_feature="first_upward_face_toe_deficit",penalized_episodes=count,
                       total_penalty_magnitude=-total)
    else:
        summary.update(reward_feature="clearance_and_stable_first_tread",positive_episodes=count,
                       total_first_step_bonus=total)
    return summary


def assign_rewards(batch, events, apply_bonus):
    """Attribute earned physical ticks to their exact generating action; preserve terminal bootstraps."""
    reward = batch["reward"].clone()
    slots = batch["slot"]
    for event in events:
        delta = event.get("reward_delta",event.get("bonus",0.))
        if delta == 0:
            continue
        tick = event["credit_tick"]
        row = (slots == event["slot"]) & (batch["episode_tick"] < tick) & (batch["accepted_tick"] >= tick)
        if row.sum().item() != 1:
            raise ValueError("Physical credit does not map to exactly one action")
        if apply_bonus:
            reward[row] += delta
    adv,ret = rollout_gae(batch,reward,len(events),.95)
    if not apply_bonus:
        torch.testing.assert_close(adv,batch["advantage"],rtol=0,atol=0)
        torch.testing.assert_close(ret,batch["returns"],rtol=0,atol=0)
    return dict(batch,reward=reward,advantage=adv,returns=ret)


def rollout_gae(batch, reward, lane_count, gae_lambda):
    """Recover each lane's action clock before propagating its own TD residuals."""
    slots = batch["slot"]
    times = batch["episode_tick"] // POLICY_STEPS
    if (batch["episode_tick"] % POLICY_STEPS).any():
        raise ValueError("Unexpected policy action clock")
    if ((slots < 0) | (slots >= lane_count)).any() or (times < 0).any():
        raise ValueError("Invalid lane or action time")
    shape = (int(times.max().item())+1,lane_count)
    valid = torch.zeros(shape,dtype=torch.bool,device=reward.device)
    valid[times,slots] = True
    if valid.sum().item() != len(slots):
        raise ValueError("Duplicated action clocks or lane indices")
    def full(column):
        result = column.new_zeros(shape)
        result[times,slots] = column
        return result
    adv,ret = stair_gae(full(reward),full(batch["value"]),full(batch["next_value"]),
                        full(batch["terminal"]),valid,gamma=1.,gae_lambda=gae_lambda)
    return adv[times,slots],ret[times,slots]


def compare_children(root, arm="treatment"):
    summaries = [json.loads((root/name/"update.json").read_text()) for name in ("control",arm)]
    a,b = summaries
    for key in ("parent_sha256","batch_sha256","physics_receipt_sha256","decision_rows","training_episodes",
                "optimizer_steps_this_update","matched_resets","outcomes"):
        if a[key] != b[key]:
            raise ValueError(f"Unmatched A/B metadata: {key}")
    if a["added_reward"] != 0 or b["added_reward"] == 0:
        raise ValueError("The measured reward intervention was not isolated")
    states = []
    for summary in summaries:
        if file_digest(Path(summary["path"])) != summary["sha256"]:
            raise ValueError("Child checkpoint digest changed")
        states.append(torch.load(summary["path"],map_location="cpu",weights_only=True))
    for key in ("torch_rng","cuda_rng"):
        if not torch.equal(states[0][key],states[1][key]):
            raise ValueError(f"The paired updates consumed different random draws: {key}")
    changes = []
    for key,weight in states[0]["mean_policy"].items():
        if weight.is_floating_point():
            difference = (weight - states[1]["mean_policy"][key]).abs()
            changes.append((int(difference.count_nonzero()),float(difference.max())))
    changed = sum(count for count,_ in changes)
    if not changed:
        raise ValueError("The trained actors are identical despite observed nonzero first-step credit")
    path = root / ("training-comparison.json" if arm == "treatment" else f"{arm}-comparison.json")
    result = dict(parent_sha256=a["parent_sha256"],comparison_arm=arm,
            control_sha256=a["sha256"],treatment_sha256=b["sha256"],batch_sha256=a["batch_sha256"],
            physics_receipt_sha256=a["physics_receipt_sha256"],transitions_each=a["decision_rows"],
            adam_updates_each=a["optimizer_steps_this_update"],episodes_each=a["training_episodes"],
            matched_rng_after_updates=True,changed_actor_elements=changed,
            max_abs_actor_difference=max(maximum for _,maximum in changes),
            nonzero_reward_events=b.get("nonzero_events",b.get("positive_events",0)),total_signed_reward_delta=b["added_reward"])
    if arm == "riser-deficit":
        result.update(riser_deficit_penalty_events=result["nonzero_reward_events"],penalty_magnitude=-b["added_reward"])
    else:
        result.update(treatment_credit_events=result["nonzero_reward_events"],treatment_added_return=b["added_reward"])
    replace_json(path,result)


def optimize(root, arm, model_dir, device):
    common = root / "common"
    collection = json.loads((common/"collection.json").read_text())
    source = root/"parent.pt"
    receipt = Path(collection["archive_path"])
    dataset = Path(collection["batch_path"])
    if (file_digest(source) != collection["parent_sha256"] or file_digest(receipt) != collection["archive_sha256"]
            or file_digest(dataset) != collection["batch_sha256"]
            or GAIT_RULE_ID != SAFE_GAIT_RULE_ID or collection["gait_rule_id"] != SAFE_GAIT_RULE_ID):
        raise ValueError("A/B inputs or calibrated safety contract differ from their seals")
    output = root/arm
    output.mkdir(exist_ok=True)
    checkpoint = output/"checkpoint-0001.pt"
    if checkpoint.exists():
        raise FileExistsError(f"Child checkpoint already exists at {checkpoint}")
    deficit = arm == "riser-deficit"
    if deficit:
        primary = json.loads((root/"treatment"/"first-step-events.json").read_text())
        if not (root/"training-comparison.json").is_file() or any(
                e["course"] != "down" and e["bonus"] > 0 for e in primary["lanes"]):
            raise ValueError("The conditional independent follow-up requires a sealed primary A/B with zero ascent credit")
    features = analyze_archive(receipt,collection["toe_local_m"],deficit=deficit)
    if features["checkpoint_sha256"] != collection["parent_sha256"] or features["sampled_episodes"] != 75:
        raise ValueError("Wrong parent policy or incomplete matched cohort")
    replace_json(output/("riser-deficit-events.json" if deficit else "first-step-events.json"),features)
    if arm != "control" and not features["nonzero_episodes"]:
        raise ValueError("The isolated intervention supplied zero credit on this rollout")

    torch.set_num_threads(1)
    parent = torch.load(source,map_location="cpu",weights_only=True)
    sampled = torch.load(dataset,map_location="cpu",weights_only=True)
    batch = {k:v.to(device) for k,v in sampled["batch"].items()}
    if len(batch["reward"]) != collection["transitions"] or not torch.all(
            torch.bincount(batch["slot"],minlength=75).cpu() == torch.tensor(collection["policy_steps"])):
        raise ValueError("Sealed on-policy transition counts differ")
    batch = assign_rewards(batch,features["lanes"],arm!="control")
    net = StairMeanPolicy().to(device)
    critic = make_critic(device)
    net.load_state_dict(parent["mean_policy"],strict=True)
    critic.load_state_dict(parent["critic"],strict=True)
    log_std = torch.nn.Parameter(parent["log_std"].to(device))
    optimizer = torch.optim.Adam([*net.parameters(),*critic.parameters(),log_std],lr=LEARNING_RATE)
    restore_ppo_optimizer(optimizer, parent["optimizer"], net, critic, log_std)
    teacher = StairMeanPolicy(model_dir).to(device).eval().requires_grad_(False)
    torch.set_rng_state(sampled["torch_rng"])
    torch.cuda.set_rng_state(sampled["cuda_rng"],device)
    stats = ppo_update(net,critic,log_std,optimizer,batch,teacher=teacher)
    n_steps = stats["optimizer_steps"]
    if n_steps != EPOCHS*MINIBATCHES:
        raise RuntimeError(f"PPO used {n_steps} Adam steps; matched predeclared budget requires {EPOCHS*MINIBATCHES}")
    current = parent["progress"]
    progress = dict(current,ppo_updates=current["ppo_updates"]+1,optimizer_steps=current["optimizer_steps"]+n_steps,
                    rollouts_attempted=current["rollouts_attempted"]+1,transitions=current["transitions"]+len(batch["reward"]),
                    status="experiment",gait_rule_id=GAIT_RULE_ID,experiment_arm=arm,experiment_parent_sha256=collection["parent_sha256"],
                    checkpoint_sequence=current["checkpoint_sequence"]+1)
    output_state = dict(mean_policy=net.state_dict(),critic=critic.state_dict(),log_std=log_std.detach(),
                        optimizer=optimizer.state_dict(),progress=progress,torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device),geometry_profile=current["geometry_profile"])
    atomic_write(checkpoint,lambda stream:torch.save(output_state,stream))
    digest = file_digest(checkpoint)
    ticket = dict(path=str(checkpoint),sha256=digest)
    (root / "backup-jobs").mkdir(exist_ok=True)
    replace_json(root/"backup-jobs"/f"{arm}-0001.json",ticket)
    replace_json(output/"update.json",dict(**ticket,arm=arm,parent_sha256=collection["parent_sha256"],
        batch_sha256=collection["batch_sha256"],physics_receipt_sha256=collection["archive_sha256"],
        decision_rows=len(batch["reward"]),training_episodes=75,optimizer_steps_this_update=n_steps,
        matched_resets=collection["reset_deltas"],outcomes=dict(Counter(collection["terminal_outcomes"])),
        reward_feature=features["reward_feature"] if arm!="control" else "original",
        nonzero_events=features["nonzero_episodes"] if arm!="control" else 0,
        added_reward=features["total_reward_delta"] if arm!="control" else 0.,
        stats=stats,progress=progress))
    if arm != "control" and (root/"control"/"update.json").is_file():
        compare_children(root,arm)
    print(arm,digest,n_steps,len(batch["reward"]),features["total_reward_delta"] if arm!="control" else 0.,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--arm",choices=("control","treatment","riser-deficit"),required=True)
    parser.add_argument("--model",type=Path,default=Path("/workspace/stair-model"))
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    optimize(args.run.resolve(),args.arm,args.model,args.device)


if __name__ == "__main__":
    main()
