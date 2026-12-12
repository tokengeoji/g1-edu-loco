# Author: Codex (IIC)
"""Run an isolated official PPO continuation with the original clock or restored adaptive curriculum."""
import argparse
from pathlib import Path
import os


def train(args):
    import hashlib
    import torch
    from omni.usd import get_context
    from simulation.isaaclab.stair_ppo_optimizer import is_adaptive, restore_ppo_optimizer
    from simulation.isaaclab.stair_official import MODE
    from simulation.isaaclab.stair_policy import StairInputs
    from simulation.isaaclab.stair_train import (
        USD, complete_conditions, file_digest, initial_batch, make_critic, ppo_update, replace_json,
        sample_approach_offsets, save_checkpoint,
    )
    from simulation.isaaclab.stair_vector_collect import collect_vector_rollout
    from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
    from simulation.isaaclab.stair_vector_env import StairVectorEnv
    from simulation.isaaclab.stair_vector_trace import VectorStairTrace
    from simulation.isaaclab.stair_verification import actor_digest
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    parent = args.checkpoint.resolve(strict=True)
    if file_digest(parent) != args.sha256:
        raise ValueError("Unexpected parent checkpoint")
    state = torch.load(parent, map_location="cpu", weights_only=True)
    progress = state["progress"].copy()
    parent_adam_steps = [int(value["step"]) for value in state["optimizer"]["state"].values()]
    if (progress["ppo_updates"] != args.update or progress["initialization_mode"] != MODE or progress["physical_envs"] != 75):
        raise ValueError("Expected a matching official 75-lane parent")
    curriculum = progress.get("training_command_curriculum")
    if args.continue_adaptive:
        if not curriculum or curriculum["mode"] != "random-speed-entry-v3" or not progress.get("training_heading_reward"):
            raise ValueError("Adaptive continuation requires the saved random-entry-v3 and heading phase")
    elif curriculum:
        raise ValueError("Original clock control requires the pre-curriculum parent")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    net = StairMeanPolicy(args.model).to(args.device)
    policy = StairInputs(args.model, args.device, net=net)
    critic = make_critic(args.device)
    log_std = torch.nn.Parameter(state["log_std"].to(args.device))
    optimizer = torch.optim.Adam([*net.parameters(), *critic.parameters(), log_std])
    net.load_state_dict(state["mean_policy"], strict=True)
    critic.load_state_dict(state["critic"], strict=True)
    restore_ppo_optimizer(optimizer, state["optimizer"], net, critic, log_std)
    if args.continue_adaptive != is_adaptive(optimizer):
        raise ValueError("Requested optimizer differs from the restored checkpoint")
    initial_policy_rate = optimizer.param_groups[0]["lr"]

    courses = initial_batch(75)
    vector_policy = VectorStairInputs(args.model, len(courses), args.device)
    env = StairVectorEnv(courses, policy.cfg, USD, args.device,
                         camera_factory=lambda cfg, count, device: VectorStairDepth(count, cfg, device))
    env.joints.verify_axes(env.robot, env.sim, get_context().get_stage(), env.robot_prim_path)
    rollout = progress["rollouts_attempted"] + 1
    offsets = sample_approach_offsets(args.seed, rollout, len(courses))
    label = "adaptive" if args.continue_adaptive else "fixed"
    trace = VectorStairTrace(output/"partial-traces", run_id=f"{output.name}/{label}-ppo-{rollout}",
                             seed=args.seed, policy_mode="ppo_sample")
    trace.checkpoint_path, trace.checkpoint_sha256 = str(parent), args.sha256
    # Match the trainer after it restores checkpoint RNG following renderer startup.
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"], device=args.device)
    command = dict(mode=curriculum["mode"], seed=args.seed, rollout=rollout) if args.continue_adaptive else None
    batch, slots, metadata = collect_vector_rollout(
        env, courses, None, critic, log_std, net, vector_policy, reset_deltas=offsets, trace=trace,
        command_experiment=command, heading_penalty=args.continue_adaptive)
    complete_conditions(slots, courses)
    batch = {k: v.clone() if torch.is_inference(v) else v for k, v in batch.items()}
    record = metadata["episode_archive"]
    receipt = output / "partial-traces" / record["receipt_path"]
    if file_digest(receipt) != record["receipt_sha256"]:
        raise RuntimeError("Training rollout receipt digest changed")
    import json
    raw = receipt.parent / json.loads(receipt.read_text())["dataset"]["path"]
    if file_digest(raw) != record["dataset_sha256"]:
        raise RuntimeError("Training rollout dataset digest changed")
    applied = batch["command"].detach().cpu().unique(dim=0)
    sample_sha = None
    if args.continue_adaptive:
        import numpy as np
        from simulation.isaaclab.stair_train import atomic_write
        if (metadata["command_experiment"]["mode"] != command["mode"]
                or metadata["command_experiment"]["rollout"] != rollout or not metadata["heading_penalty_enabled"]):
            raise ValueError("New rollout differs from the restored command and reward curriculum")
        samples_path = output/"samples.npz"
        samples = {k:v.detach().cpu().numpy() for k,v in batch.items()}
        samples["ppo_cuda_rng"] = torch.cuda.get_rng_state().numpy()
        atomic_write(samples_path, lambda stream: np.savez_compressed(stream, **samples))
        sample_sha = file_digest(samples_path)
    else:
        expected = torch.tensor([[0., 0., 0.], [.5, 0., 0.]], dtype=applied.dtype)
        if not torch.equal(applied, expected):
            raise RuntimeError("Control collection failed to use the original command clock")

    stats = ppo_update(net, critic, log_std, optimizer, batch)
    steps, samples = stats["optimizer_steps"], len(batch["reward"])
    progress.update(status="training", ppo_updates=args.update+1, rollouts_attempted=rollout,
                    checkpoint_sequence=progress["checkpoint_sequence"]+1,
                    transitions=progress["transitions"]+samples, optimizer_steps=progress["optimizer_steps"]+steps)
    name = "adaptive-ppo" if args.continue_adaptive else "fixed-clock-ppo"
    child = output/f"{name}-{progress['ppo_updates']:04d}.pt"
    save_checkpoint(child, net, critic, log_std, optimizer, progress)
    restored = torch.load(child, map_location="cpu", weights_only=True)
    after = actor_digest(restored["mean_policy"])
    before = actor_digest(state["mean_policy"])
    if after == before or after != actor_digest(net.state_dict()) or progress != restored["progress"]:
        raise RuntimeError("Control checkpoint after PPO did not verify")
    replace_json(output/"train-verified.json", dict(
        parent=str(parent), parent_sha256=args.sha256, parent_progress=state["progress"],
        checkpoint=str(child), checkpoint_sha256=file_digest(child), bytes=child.stat().st_size,
        child_progress=progress, actor_sha256_before=before, actor_sha256_after=after,
        seed=args.seed, reset_deltas=offsets, rollout=rollout, command_values=applied.tolist() if not command else None,
        command_experiment=metadata.get("command_experiment"), initial_policy_lr=initial_policy_rate,
        sampled_outcomes=record["outcomes"], samples_sha256=sample_sha,
        trainable=["actor", "encoder", "critic", "log_std"], restored_adam=True,
        restored_torch_rng_sha256=hashlib.sha256(state["torch_rng"].numpy().tobytes()).hexdigest(),
        restored_cuda_rng_sha256=hashlib.sha256(state["cuda_rng"].numpy().tobytes()).hexdigest(),
        slots=75, new_transitions=samples, ppo=stats, receipt=str(receipt),
        receipt_sha256=record["receipt_sha256"], dataset_sha256=record["dataset_sha256"],
        initial_steps=parent_adam_steps,
        final_steps=[int(value["step"]) for value in restored["optimizer"]["state"].values()],
        optimizer_updates=1))


def main():
    from isaaclab.app import AppLauncher
    from simulation.isaaclab.stair_train import check_runtime
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-adaptive", action="store_true",
                        help="Continue a split-optimizer child on freshly sampled random-entry-v3 terrain")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=31001)
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if (args.device != "cuda:0" or not args.enable_cameras or not args.headless or
            os.getenv("G1_STAIR_SAFE_FINISH") != "1" or os.getenv("G1_STAIR_COMMAND_PROTOCOL") != "operator-clock-v1"
            or os.getenv("G1_STAIR_LANE_LAYOUT") != "legacy"):
        parser.error("Use the original native clock, strict finish, and legacy GPU camera layout")
    check_runtime()
    app = AppLauncher(args).app
    try:
        train(args)
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
