# Author: Codex (IIC)
"""Original 75-lane Isaac layout, complete archived stochastic action prefix, live policy continuation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def run(app_args):
    import torch
    from omni.usd import get_context
    from simulation.isaaclab.stair_contact_motion import configured_estimator
    from simulation.isaaclab.stair_course import geometry_batch
    from simulation.isaaclab.stair_policy import StairInputs
    from simulation.isaaclab.stair_smoke import USD
    from simulation.isaaclab.stair_slip_history_inputs import digest
    from simulation.isaaclab.stair_train import replace_json
    from simulation.isaaclab.stair_vector_collect import evaluate_vector_rollout
    from simulation.isaaclab.stair_vector_depth import VectorStairDepth,VectorStairInputs
    from simulation.isaaclab.stair_vector_env import StairVectorEnv
    from simulation.isaaclab.stair_vector_trace import VectorStairTrace,_policy_sha
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    m=json.loads((app_args.study/"replay-inputs"/f"{app_args.rollout:04d}.json").read_text())
    src=Path(m["receipt"])
    original=json.loads(src.read_text())
    data=src.parent/original["dataset"]["path"]
    if (digest(data),digest(src),digest(Path(m["checkpoint"]))) != (m["dataset_sha256"],m["receipt_sha256"],m["checkpoint_sha256"]):
        raise ValueError("Changed native source")
    device = app_args.device
    arm=configured_estimator()
    out=app_args.study / f"native-{app_args.rollout}-{arm}"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(m["seed"])
    weights=torch.load(m["checkpoint"],weights_only=True,map_location="cpu")
    actor=StairMeanPolicy().to(device).eval()
    actor.load_state_dict(weights["mean_policy"])
    std=weights["log_std"].to(device).exp()
    if _policy_sha(actor,weights["log_std"]) != m["behavior_policy_sha256"]:
        raise ValueError("Wrong source actor or exploration variance")
    courses=geometry_batch(75)
    cfg=StairInputs(Path("/workspace/stair-model"),device,net=actor).cfg
    inputs=VectorStairInputs(Path("/workspace/stair-model"),75,device)
    with np.load(data,allow_pickle=False) as arc:
        slots, ticks, actions=arc["action_slot"],arc["action_episode_tick"],arc["action_raw_action"]
        streams=[torch.from_numpy(actions[slots==i]).to(device) for i in range(75)]
        for i,seq in enumerate(streams):
            if not np.array_equal(ticks[slots==i],10*np.arange(len(seq))):
                raise ValueError("Noncontiguous archived actions")
    generators=[]
    for i in range(75):
        seed=int.from_bytes(hashlib.sha256(
            f"g1-slip-continuation-v1|{m['dataset_sha256']}|{m['seed']}|{i}".encode()).digest()[:8],"big") % (2**63-1)
        generators.append(torch.Generator(device="cpu").manual_seed(seed))

    class NativeEnv(StairVectorEnv):
        def reset(self,*,reset_profile="release",reset_deltas=None):
            return super().reset(reset_profile=reset_profile,reset_deltas=original["reset_metadata"]["reset_deltas"])

    env=NativeEnv(courses,cfg,USD,device,camera_factory=lambda c,n,d:VectorStairDepth(n,c,d))
    env.joints.verify_axes(env.robot,env.sim,get_context().get_stage(),env.robot_prim_path)

    class ArchivedActionPrefix(torch.nn.Module):
        def forward(self,body,depth):
            ids=np.flatnonzero(env.active)
            step=env.tick//10
            raw=actor(body,depth)
            for j,i in enumerate(ids):
                if step < len(streams[i]):
                    raw[j]=streams[i][step]
                else:
                    raw[j]+=std*torch.randn((29,),generator=generators[i]).to(device)
            return raw

        def state_dict(self,*args,**kwargs):
            return actor.state_dict(*args,**kwargs)

    trace=VectorStairTrace(out/"trace",run_id=f"native-{m['rollout']}-{arm}",seed=m["seed"],policy_mode="scripted_diagnostic")
    trace.checkpoint_path=m["checkpoint"]
    trace.checkpoint_sha256=m["checkpoint_sha256"]
    reports, meta=evaluate_vector_rollout(env,courses,ArchivedActionPrefix(),inputs,trace=trace,
                                          command_experiment=m["course"].get("command_experiment"))
    archive=meta["episode_archive"]
    replay_receipt=out/"trace"/archive["receipt_path"]
    new=json.loads(replay_receipt.read_text())
    path=replay_receipt.parent/new["dataset"]["path"]
    if digest(path)!=archive["dataset_sha256"] or digest(replay_receipt)!=archive["receipt_sha256"]:
        raise ValueError("Unsealed native result")
    i=m["original_slot"]
    tolerance={}
    phys=("physics_q","physics_torso_pose","physics_foot_pose")
    decisions=("action_raw_action","action_command","action_depth_history_sha256")
    with np.load(path,allow_pickle=False) as b, np.load(data,allow_pickle=False) as a:
        for field in (*phys,*decisions):
            is_phys=field in phys
            key="physics_slot" if is_phys else "action_slot"
            x=a[field][a[key]==i]
            y=b[field][b[key]==i]
            n=min(len(x),len(y))
            x,y=x[:n],y[:n]
            err=np.abs(x.astype(float)-y.astype(float)).reshape(n,-1).max(axis=1)
            bad=np.flatnonzero(err>1e-4)
            tolerance[field]=dict(common_rows=n,bitwise_equal_rows=int((err==0).sum()),max_absolute_error=float(err.max()),
                                  first_row_over_1e_4=None if not bad.size else int(bad[0]+(1 if is_phys else 0)))
    row=reports[i]
    result=dict(policy_mode="scripted_diagnostic",action_prefix="all 75 lanes use their original archived raw samples, including the original terminal action; each surviving lane subsequently uses the frozen actor with fresh seeded Gaussian samples",
                slip_estimator=arm,source_receipt_sha256=m["receipt_sha256"],checkpoint_sha256=m["checkpoint_sha256"],
                source_seed=m["seed"],original_slot=i,initial_state_matches=(new["lanes"][i]["initial_state"]==original["lanes"][i]["initial_state"]),
                original_endpoint_tick=m["endpoint_tick"],original_outcome=m["endpoint"],outcome=row["outcome"],accepted_ticks=row["accepted_ticks"],
                stable_first_support=row["support"]["ascent_levels"]>=1, all_four=row["support"]["ascent_levels"]==4,
                safe_complete=row["success"],prefix_comparison=tolerance,replay_receipt=str(replay_receipt),receipt_sha256=archive["receipt_sha256"],
                dataset_sha256=archive["dataset_sha256"])
    replace_json(out/"verified.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",required=True,type=Path)
    p.add_argument("--rollout",required=True,type=int)
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    if args.device!="cuda:0" or not args.headless or not args.enable_cameras:
        p.error("Use the training GPU with headless cameras")
    import fcntl
    from simulation.isaaclab.stair_contact_motion import configured_estimator
    arm=configured_estimator()
    out=args.study / f"native-{args.rollout}-{arm}"
    out.mkdir(exist_ok=True)
    lock=(out/".native.lock").open("a")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
    if (out/"verified.json").exists():
        raise SystemExit(0)
    app=AppLauncher(args).app
    try:
        run(args)
    finally:
        app.close(wait_for_replicator=False,skip_cleanup=True)
