# Author: Codex (IIC)
"""Replay privileged value features and measurement changes on one sealed official rollout."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from simulation.isaaclab.stair_course import Course
from simulation.isaaclab.stair_critic_context import FIELDS, append_context, make_stair_critic
from simulation.isaaclab.stair_sensor_trial import masked_blur
from simulation.isaaclab.stair_slip import LoadedFootSlip


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def sensor_replay(arrays):
    raw = torch.from_numpy(arrays["depth_raw_axial_m"][:,18:,16:48]).double()
    reference = torch.from_numpy(arrays["depth_left_axial_m"][:,18:,16:48]).double()
    old = torch.from_numpy(arrays["depth_processed"]).double() * 2.5
    kernel = torch.exp(-.5 * torch.arange(-1,2,dtype=torch.float64).square())
    candidate = torch.cat([masked_blur(rows, 2.5, kernel/kernel.sum()) for rows in raw.split(128)])
    valid = torch.isfinite(raw)
    mismatch = (~valid & torch.isfinite(reference) & (reference >= .30) & (reference <= 2.5))
    target = reference[mismatch]
    # This is a virtual left-camera reference, not an independently measured stereo return.
    return dict(frames=len(raw), cropped_pixels=valid.numel(), missing=int((~valid).sum()), eligible=int(mismatch.sum()),
                old_mae_m=float((old[mismatch] - target).abs().mean()),
                masked_mae_m=float((candidate[mismatch] - target).abs().mean()),
                clipped_fallback_pixels=int((candidate[mismatch] == 2.5).sum()))


def critic_replay(batch, arrays, receipt, parent):
    torch.manual_seed(31001)
    critics = [make_stair_critic("cpu") for _ in range(2)]
    for critic in critics:
        critic.load_state_dict(parent["critic"])
    critics[1].with_context()
    base = torch.from_numpy(batch["critic_input"])
    rows = torch.empty(len(base), len(FIELDS))
    slots, ticks = batch["slot"], batch["episode_tick"]
    physics_slots = arrays["physics_slot"]
    physics = {key:arrays["physics_"+key] for key in ("torso_pose","torso_vel","foot_pose","foot_surface_load")}
    for lane in receipt["lanes"]:
        i=lane["slot"]
        ids=np.flatnonzero(slots==i)
        order=ids[np.argsort(ticks[ids])]
        mask=physics_slots==i
        link={key:torch.from_numpy(np.concatenate(([np.asarray(lane["initial_state"][key],dtype=np.float32)],
                   physics[key][mask]))).float() for key in ("torso_pose","torso_vel","foot_pose")}
        force=physics["foot_surface_load"][mask,:,:,1:].sum(axis=2)
        threshold=lane["support"]["support_threshold_n"]
        tracker=SimpleNamespace(weight=10*threshold,slip=LoadedFootSlip(),
                                value_load=np.zeros(2),value_slip_speed=np.zeros(2))
        course=Course(lane["course"],lane["rise_m"],going_m=lane["going_m"])
        step=0
        for row in order:
            t=int(ticks[row])
            while step<t:
                load=force[step,:,0]
                weighted=force[step,:,1]
                tracker.value_load=load
                tracker.value_slip_speed=np.divide(weighted,load,out=np.zeros_like(load),where=load>0)
                tracker.slip.observe(step+1,load,weighted,threshold)
                step+=1
            features=append_context(base[row:row+1],critics[1],link["torso_pose"][t:t+1],link["torso_vel"][t:t+1],
                                    link["foot_pose"][t:t+1],[course],[tracker])
            rows[row]=features[0,len(base[0]):]
    extended=torch.cat((base,rows),1)
    targets=torch.from_numpy(batch["returns"])
    train=torch.from_numpy(slots%5!=0)
    opt_steps=20
    results=[]
    with torch.no_grad():
        preds=[c(x).flatten() for c,x in zip(critics,(base,extended))]
        start_error=float((preds[0]-preds[1]).abs().max())
        archive_error=float((preds[0]-torch.from_numpy(batch["value"])).abs().max())
    indices=torch.nonzero(train).flatten()
    rng=torch.Generator().manual_seed(31001)
    parts=[indices[torch.randperm(len(indices),generator=rng)[:768]] for _ in range(opt_steps)]
    for critic,x in zip(critics,(base,extended)):
        opt=torch.optim.Adam(critic.parameters(), lr=.0003)
        test_mse=lambda: float((critic(x[~train]).flatten()-targets[~train]).square().mean().detach())
        before=test_mse()
        for part in parts:
            opt.zero_grad()
            nn.functional.mse_loss(critic(x[part]).flatten(), targets[part]).backward()
            nn.utils.clip_grad_norm_(critic.parameters(),1.)
            opt.step()
        results.append(dict(width=x.shape[1],heldout_mse_before=before,heldout_mse_after=test_mse()))
    return dict(fields=FIELDS,parent_value_archived_max_error=archive_error,zero_column_migration_max_error=start_error,
                train_lanes=60,test_lanes=15,train_rows=int(train.sum()),test_rows=int((~train).sum()),
                target="archived fixed GAE returns",optimizer="identical fresh Adam for value-only diagnostic",
                seed=31001,steps=opt_steps,results=results)


def reward_replay(arrays, receipt, joints):
    slots=arrays["physics_slot"]
    q,dq=arrays["physics_q"],arrays["physics_dq"]
    lower,upper,speed=(np.asarray(joints[k]) for k in ("position_lower_rad","position_upper_rad","max_speed_rad_s"))
    risk=np.clip(np.maximum(1-np.minimum(q-lower,upper-q)/(.05*(upper-lower)),1-(speed-np.abs(dq))/(.20*speed)),0,1)
    ankle=np.stack([np.max(risk[:,[joints["order_physx"].index(f"{side}_ankle_{axis}_joint") for axis in ("pitch","roll")]],axis=1) for side in ("left","right")],axis=1)
    loads=arrays["physics_foot_surface_load"][:,:,:,1].sum(axis=2)
    term = "support_ankle_risk_s"
    recorded = "action_reward_terms" in arrays
    if recorded:
        action_slots = arrays["action_slot"]
        observed = arrays["action_reward_terms"][:, receipt["reward_names"].index(term)]
    totals=[]
    for lane in receipt["lanes"]:
        mask=slots==lane["slot"]
        all_support=-.2*.002*np.where(loads[mask]>=lane["support"]["support_threshold_n"],ankle[mask],0).max(axis=1).sum()
        old = (float(observed[action_slots == lane["slot"]].sum(dtype=np.float64))
               if recorded else lane["reward_terms"].get(term, 0.))
        totals.append(dict(slot=lane["slot"],course=lane["course"],old=old,all_loaded=float(all_support),outcome=lane["outcome"],
                           return_old=lane["reward"],return_equal_deadline=lane["reward"]-.5*(lane["outcome"]=="deadline")))
    return dict(rows=totals,old_sum=sum(x["old"] for x in totals),all_loaded_sum=sum(x["all_loaded"] for x in totals),
                changed=sum(abs(x["old"]-x["all_loaded"])>1e-7 for x in totals),
                outcomes=dict(Counter(x["outcome"] for x in totals)),terminal_weight_after_20s_at_gamma_099=.99**1000)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("samples","parent","receipt","manifest","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    rec=json.loads(args.receipt.read_bytes())
    data=args.receipt.parent/rec["dataset"]["path"]
    if digest(data)!=rec["dataset"]["sha256"] or digest(args.parent)!=rec["checkpoint_sha256"]:
        raise ValueError("Parent or physical archive digest mismatch")
    parent=torch.load(args.parent,map_location="cpu",weights_only=True)
    with np.load(args.samples,allow_pickle=False) as batch,np.load(data,allow_pickle=False) as trace:
        result=dict(receipt=str(args.receipt),raw=str(data),physics_sha256=rec["dataset"]["sha256"],
                    parent_sha256=rec["checkpoint_sha256"],samples_sha256=digest(args.samples),
                    sensor=sensor_replay(trace),reward=reward_replay(trace,rec,json.loads(args.manifest.read_bytes())["joints"]),
                    critic=critic_replay(batch,trace,rec,parent))
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
