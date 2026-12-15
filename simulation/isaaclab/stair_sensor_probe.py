# Author: Codex (IIC)
"""Run clean and stressed actor observations on identical three-course Isaac resets."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path


def run(args):
    import numpy as np
    import torch
    from simulation.isaaclab.stair_course import Course
    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_smoke import USD, load_checkpoint_policy
    from simulation.isaaclab.stair_vector_collect import evaluate_vector_rollout
    from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
    from simulation.isaaclab.stair_vector_env import StairVectorEnv
    from simulation.isaaclab.stair_vector_trace import VectorStairTrace

    torch.set_num_threads(1)
    torch.manual_seed(31001)
    model=Path("/workspace/stair-model")
    actor,parent=load_checkpoint_policy(args.parent)
    courses=[Course(k,.05,going_m=.26) for k in ("up","down","continuous")]
    policy=VectorStairInputs(model,3,"cuda:0")
    env=StairVectorEnv(courses,load_config(model),USD,"cuda:0",camera_factory=lambda cfg,n,d:VectorStairDepth(n,cfg,d))
    actor=actor.to("cuda:0")
    results={}
    for arm,noise,stereo in (("clean","clean","legacy"),("noisy","noisy-eval","legacy"),
                              ("masked","clean","masked-blur-v1"),("subpixel","clean","subpixel-v1")):
        os.environ["G1_STAIR_OBS_NOISE"]=noise
        os.environ["G1_STAIR_STEREO_FILTER"]=stereo
        policy.stereo_filter=env.camera.stereo_filter=stereo
        trace=VectorStairTrace(args.directory/arm,run_id=arm,seed=31001,policy_mode="student_mean",retain_milestones=False)
        trace.checkpoint_path=str(args.parent)
        trace.checkpoint_sha256=parent["sha256"]
        reports,meta=evaluate_vector_rollout(env,courses,actor,policy,trace=trace,
                command_experiment=dict(mode="random-speed-entry-v3",seed=31001,rollout=0))
        receipt=args.directory/arm/meta["episode_archive"]["receipt_path"]
        rec=json.loads(receipt.read_bytes())
        raw=receipt.parent/rec["dataset"]["path"]
        with np.load(raw,allow_pickle=False) as data:
            first=np.flatnonzero(data["action_episode_tick"]==0)
            first_raw=data["action_raw_action"][first]
            if arm=="clean":
                reference=first_raw.copy()
                reset=[lane["initial_state"] for lane in rec["lanes"]]
            ids=data["action_depth_history_frame_ids"]
            depth_slots=data["depth_slot"]
            processed=data["depth_processed"]
            frames=data["depth_frame_id"]
            action_slots=data["action_slot"]
            hashes=data["action_depth_history_sha256"]
            from hashlib import sha256
            for slot in range(3):
                rows=action_slots==slot
                f=depth_slots==slot
                images=processed[f][np.argsort(frames[f])]
                for indices,fingerprint in zip(ids[rows],hashes[rows],strict=True):
                    if sha256(images[indices].tobytes()).digest()!=fingerprint.tobytes():
                        raise RuntimeError("Recorded camera indices do not reconstruct the actor input")
        with raw.open("rb") as stream:
            assert file_digest(stream,"sha256").hexdigest()==rec["dataset"]["sha256"]
        results[arm]=dict(actor_sensors=meta["actor_sensors"],raw=str(raw),sha256=rec["dataset"]["sha256"],
                         checked_depth_histories=len(ids),same_initial_poses=all(a["torso_pose"]==b["initial_state"]["torso_pose"] for a,b in zip(reset,rec["lanes"])),
                         initial_action_delta_max=float(np.abs(first_raw-reference).max()),outcomes=[r["outcome"] for r in reports])
        (args.directory/"summary.json").write_text(json.dumps(dict(parent_sha256=parent["sha256"],seed=31001,arms=results),indent=2)+"\n")


if __name__=="__main__":
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("directory",type=Path)
    args=p.parse_args()
    args.directory.mkdir(exist_ok=True,parents=True)
    app=AppLauncher(headless=True,enable_cameras=True,device="cuda:0").app
    try:
        run(args)
    finally:
        app.close(wait_for_replicator=False,skip_cleanup=True)
