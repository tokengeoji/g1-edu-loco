# Author: Codex (IIC)
"""Collect one shared on-policy batch for a matched, one-update first-step reward experiment."""
import argparse
from pathlib import Path


def collect(args):
    import json
    import torch
    from simulation.isaaclab.stair_course import GAIT_RULE_ID, SAFE_GAIT_RULE_ID, geometry_batch
    from simulation.isaaclab.stair_smoke import USD
    from simulation.isaaclab.stair_train import atomic_write, file_digest, make_critic, replace_json, sample_approach_offsets
    from simulation.isaaclab.stair_vector_collect import collect_vector_rollout
    from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
    from simulation.isaaclab.stair_vector_env import StairVectorEnv, read_sole_shapes
    from simulation.isaaclab.stair_vector_trace import VectorStairTrace
    from simulation.isaaclab.stair_vision_probe import toe_landmarks
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    root = args.run.resolve()
    folder = root / "common"
    folder.mkdir(exist_ok=False)
    source = root / "parent.pt"
    digest = file_digest(source)
    parent = torch.load(source, map_location="cpu", weights_only=True)
    if digest != json.loads((root/"parent.json").read_text())["sha256"] or GAIT_RULE_ID != SAFE_GAIT_RULE_ID:
        raise ValueError("A pinned parent and the calibrated safety contract are required for both arms")
    torch.set_num_threads(1)
    courses = geometry_batch(75)
    if len({(c.kind,c.rise_m,c.going_m) for c in courses}) != 75 or not all(c.safe_finish for c in courses):
        raise ValueError("Expected all 75 unique, safety-graded training geometries")
    net = StairMeanPolicy().to(args.device)
    critic = make_critic(args.device)
    net.load_state_dict(parent["mean_policy"],strict=True)
    critic.load_state_dict(parent["critic"],strict=True)
    deviation = parent["log_std"].to(args.device)
    inputs = VectorStairInputs(args.model, 75, args.device)
    env = StairVectorEnv(courses, inputs.cfg, USD, args.device,
                         camera_factory=lambda cfg,count,device: VectorStairDepth(count,cfg,device))
    landmarks = toe_landmarks(read_sole_shapes(env.stage,env.robot_prim_path)).tolist()
    rollout = parent["progress"]["rollouts_attempted"] + 1
    reset = sample_approach_offsets(args.seed,rollout,75)
    trace = VectorStairTrace(folder / "traces",run_id="shared-ppo-parent-rollout",seed=args.seed,
                             policy_mode="ppo_sample", retain_milestones=False)
    trace.checkpoint_sha256, trace.checkpoint_path = digest, str(source)
    torch.set_rng_state(parent["torch_rng"])
    torch.cuda.set_rng_state(parent["cuda_rng"],args.device)
    print("Collecting 75 matched on-policy trajectories",flush=True)
    batch,reports,meta = collect_vector_rollout(env,courses,None,critic,deviation,net,inputs,
                                                reset_deltas=reset,trace=trace)
    if len(reports) != 75 or any(lane["batch_cut"] for lane in reports):
        raise RuntimeError("A matched rollout lane did not reach a physical terminal")
    dataset = folder/"on-policy.pt"
    atomic_write(dataset, lambda stream: torch.save(dict(batch={k:v.cpu() for k,v in batch.items()},
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(args.device)),stream))
    archive = meta["episode_archive"]
    receipt = folder / "traces" / archive["receipt_path"]
    if file_digest(receipt) != archive["receipt_sha256"]:
        raise ValueError("Sealed physical receipt differs from collector metadata")
    replace_json(folder/"collection.json",dict(parent_sha256=digest,seed=args.seed,reset_deltas=reset,
        gait_rule_id=GAIT_RULE_ID,rollout=rollout,transitions=len(batch["reward"]),lanes=75,
        toe_local_m=landmarks,archive_path=str(receipt),archive_sha256=archive["receipt_sha256"],
        batch_path=str(dataset),batch_sha256=file_digest(dataset),terminal_outcomes=[r["outcome"] for r in reports],
        policy_steps=[r["policy_steps"] for r in reports]))
    print("Sealed common PPO batch",len(batch["reward"]),str(receipt),flush=True)


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    parser.add_argument("--seed", type=int, default=31001)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.headless or not args.enable_cameras or args.device != "cuda:0":
        parser.error("Use headless CUDA and calibrated RTX cameras")
    app = AppLauncher(args).app
    try:
        collect(args)
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
