# Author: Codex (IIC)
"""Read-only reward and frozen-parent gradient diagnostics for a sealed three-arm experiment."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from simulation.isaaclab.stair_safe_step_train import analyze_archive, assign_rewards
from simulation.isaaclab.stair_slip import SAFE_GAIT_RULE_ID
from simulation.isaaclab.stair_train import file_digest, replace_json
from simulation.policy.training_prep.ppo_rollout import raw_action_distribution
from simulation.policy.training_prep.stair_network import StairMeanPolicy


def frozen_gradients(root, model_dir):
    """Full-batch actor derivatives at the common behavior parameters, before any Adam or clipping."""
    torch.set_num_threads(2)
    source = torch.load(root/"parent.pt",map_location="cpu",weights_only=True)
    saved = torch.load(root/"common"/"on-policy.pt",map_location="cpu",weights_only=True)
    batch = saved["batch"]
    arms = ("control","treatment","riser-deficit")
    advantages, summaries = {}, {}
    for arm in arms:
        name = "riser-deficit-events.json" if arm == "riser-deficit" else "first-step-events.json"
        events = json.loads((root/arm/name).read_text())["lanes"]
        raw = assign_rewards(batch,events,arm!="control")["advantage"]
        advantages[arm] = (raw-raw.mean()) / raw.std(unbiased=False).clamp_min(1e-8)
        summaries[arm] = dict(mean=float(raw.mean()),sd=float(raw.std(unbiased=False)),
                              min=float(raw.min()),max=float(raw.max()))
    student = StairMeanPolicy().eval()
    student.load_state_dict(source["mean_policy"])
    teacher = StairMeanPolicy(model_dir).eval().requires_grad_(False)
    log_std = source["log_std"]
    params = tuple(student.parameters())
    accum = {key:[torch.zeros_like(p) for p in params] for key in ("ppo","approach_teacher","landing_minus_control","deficit_minus_control")}
    count = len(batch["reward"])
    mask_count = int(batch["before_first_riser"].sum())
    for start in range(0,count,128):
        idx = slice(start,start+128)
        mean = student(batch["body_history"][idx],batch["depth_history"][idx])
        logp = raw_action_distribution(mean,log_std).log_prob(batch["raw_action"][idx])
        teacher_mean = teacher(batch["body_history"][idx],batch["depth_history"][idx])
        error = (mean - teacher_mean) / log_std.exp()
        teacher_loss = torch.nn.functional.smooth_l1_loss(error,torch.zeros_like(error),reduction="none").sum(dim=1)
        losses = dict(ppo=-(advantages["control"][idx]*logp).sum()/count,
                      approach_teacher=(teacher_loss*batch["before_first_riser"][idx]).sum()/count)
        for arm,key in (("treatment","landing_minus_control"),("riser-deficit","deficit_minus_control")):
            losses[key] = -((advantages[arm][idx]-advantages["control"][idx])*logp).sum()/count
        for i,(key,loss) in enumerate(losses.items()):
            grads = torch.autograd.grad(loss,params,retain_graph=i<len(losses)-1)
            for result,grad in zip(accum[key],grads):
                result.add_(grad.detach())
    flat = {k:torch.cat([g.reshape(-1) for g in vals]).double() for k,vals in accum.items()}
    joint = flat["ppo"]+flat["approach_teacher"]
    norms = {k:float(v.norm()) for k,v in flat.items()}
    deltas = {}
    for arm in ("treatment","riser-deficit"):
        diff = advantages[arm]-advantages["control"]
        deltas[arm] = dict(normalized_advantage_delta_rms=float(diff.square().mean().sqrt()),
                           normalized_advantage_delta_max=float(diff.abs().max()))
    return dict(parent_sha256=file_digest(root/"parent.pt"),batch_sha256=file_digest(root/"common"/"on-policy.pt"),
        method="CPU full-batch actor derivative at behavior-policy ratio one; no parameter updates, Adam, critic, entropy, clipping or minibatch variation",
        n=count,approach_rows=mask_count,mean_action_std=float(log_std.exp().mean()),
        parent_adam_lr=source["optimizer"]["param_groups"][0]["lr"],advantage_summary=summaries,
        advantage_changes=deltas,actor_gradient_l2=norms,teacher_plus_ppo_l2=float(joint.norm()),
        teacher_and_ppo_cosine=float(torch.dot(flat["ppo"],flat["approach_teacher"])/(flat["ppo"].norm()*flat["approach_teacher"].norm())),
        landing_gradient_change_fraction_of_joint=norms["landing_minus_control"]/float(joint.norm()),
        deficit_gradient_change_fraction_of_joint=norms["deficit_minus_control"]/float(joint.norm()))


def reward_audit(receipt_path, landmarks):
    meta = json.loads(receipt_path.read_text())
    landing = analyze_archive(receipt_path,landmarks)
    deficit = analyze_archive(receipt_path,landmarks,deficit=True)
    data = receipt_path.parent/meta["dataset"]["path"]
    with np.load(data,allow_pickle=False) as raw:
        slots,terms = raw["action_slot"],raw["action_reward_terms"]
    lanes = []
    for lane,x,y in zip(meta["lanes"],landing["lanes"],deficit["lanes"],strict=True):
        row = terms[slots==lane["slot"]].sum(axis=0,dtype=np.float64)
        base = float(row.sum())
        if abs(base-lane["reward"]) > 1e-4:
            raise ValueError("Action reward terms do not sum to the reported trajectory return")
        slip = x["first_slip"]
        valid = meta["gait_rule_id"] == SAFE_GAIT_RULE_ID or slip is None
        returns = dict(control=base,treatment=base+x["reward_delta"],riser_deficit=base+y["reward_delta"])
        lanes.append(dict(slot=lane["slot"],kind=lane["course"],rise_m=lane["rise_m"],going_m=lane["going_m"],
            profile=lane["behavior_provenance"].get("scripted_control","sampled_policy"),outcome=lane["outcome"],
            accepted_s=lane["accepted_ticks"]*.002,first_slip_tick=None if slip is None else slip["accepted_tick"],
            safe_complete=lane["outcome"]=="complete" and slip is None,actual_base_return=base,
            exact_matched_returns=returns if valid else None,first_step_bonus=x["reward_delta"],
            first_face_penalty=y["penalty_magnitude"],reward_terms=dict(zip(meta["reward_names"],row.tolist()))))
    groups=defaultdict(list)
    for lane in lanes:
        if lane["exact_matched_returns"] is not None:
            groups[lane["outcome"]].append(lane["exact_matched_returns"])
    aggregates={}
    for name,rows in groups.items():
        sums={arm:float(sum(row[arm] for row in rows)) for arm in rows[0]}
        aggregates[name]=dict(episodes=len(rows),sums=sums,means={arm:v/len(rows) for arm,v in sums.items()})
    return dict(raw_receipt=str(receipt_path),raw_dataset_sha256=meta["dataset"]["sha256"],
                source_gait_rule=meta["gait_rule_id"],lanes=lanes,grouped_by_original_termination=aggregates,
                exact_return_scope="Old-contract episodes reaching a calibrated slip have no exact new-contract total; common v3 data contains real early slip terminals.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--model",type=Path,default=Path("/workspace/stair-model"))
    parser.add_argument("--gradients",action="store_true")
    parser.add_argument("--receipts",type=Path,nargs="+")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    collection=json.loads((args.run/"common"/"collection.json").read_text())
    reports={}
    if args.gradients:
        reports["gradients"]=frozen_gradients(args.run,args.model)
    if args.receipts:
        reports["reward_audits"]=[reward_audit(p,collection["toe_local_m"]) for p in args.receipts]
    replace_json(args.output,reports)


if __name__ == "__main__":
    main()
