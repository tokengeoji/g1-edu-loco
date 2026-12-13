# Author: Codex (IIC)
"""Evaluate a frozen checkpoint in the original lane layout while its resized trainer waits."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import mkdtemp


def isolated_rollout(output, model, label, seed, mode, count, checkpoint, digest, *, reset_deltas=None, first_burst_speed=None, command_experiment=None, heading_penalty=False, save_ppo_batch=False):
    from simulation.isaaclab.stair_train import complete_conditions, initial_batch, pin_trace_checkpoint, replace_json

    checkpoint = pin_trace_checkpoint(output, checkpoint, digest)
    root = output / "physical-width-evaluations"
    root.mkdir(exist_ok=True)
    job = Path(mkdtemp(prefix=f"{label}-", dir=root))
    request = dict(output=str(output), model=str(model.resolve()), run_id=f"{output.parent.name}/{label}",
                   seed=seed, mode=mode, count=count, reset_deltas=reset_deltas, checkpoint=str(checkpoint), checkpoint_sha256=digest)
    if save_ppo_batch:
        if mode != "ppo_sample":
            raise ValueError("A PPO sample export requires sampled actions")
        request["save_ppo_batch"] = True
    if command_experiment is not None:
        if first_burst_speed is not None:
            raise ValueError("Conflicting command overrides")
        request["command_experiment"] = command_experiment
    if heading_penalty:
        if mode != "ppo_sample":
            raise ValueError("The heading training reward applies only to sampled rollouts")
        request["heading_penalty_enabled"] = heading_penalty
    if first_burst_speed is not None:
        if mode != "student_mean":
            raise ValueError("First-burst comparison requires frozen mean actions")
        request["first_burst_speed_m_s"] = first_burst_speed
    replace_json(job / "request.json", request)
    with (job / "console.log").open("xb") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "simulation.isaaclab.stair_width_evaluation",
             str(job), "--owner-pid", str(os.getpid()), "--device", "cuda:0", "--headless", "--enable_cameras"],
            cwd=Path(__file__).resolve().parents[2], stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            code = process.wait()
        except BaseException:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if code:
        raise RuntimeError(f"Frozen {count}-lane evaluation exited with {code}; inspect {job / 'console.log'}")
    result = json.loads((job / "result.json").read_text())
    if result["request"] != request or result["optimizer_steps"] != 0:
        raise RuntimeError(f"Frozen lane evaluation identity mismatch at {job}")
    complete_conditions(result["reports"], initial_batch(count))
    return result["reports"], result["metadata"]


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--owner-pid", required=True, type=int)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    # The kernel releases the evaluation GPU if its owning trainer disappears.
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Unable to track the owning trainer's lifetime")
    if os.getppid() != args.owner_pid:
        raise RuntimeError("Evaluation owner has exited")
    if args.device != "cuda:0" or not args.enable_cameras or not args.headless or not Path("/.dockerenv").is_file():
        parser.error("Use the existing simulation container with headless cameras on cuda:0")
    from simulation.isaaclab.stair_train import check_runtime, file_digest, replace_json
    request = json.loads((args.job / "request.json").read_text())
    checkpoint = Path(request["checkpoint"])
    if file_digest(checkpoint) != request["checkpoint_sha256"]:
        raise ValueError("Evaluation checkpoint digest changed")
    gpu = check_runtime()
    app = AppLauncher(args).app
    try:
        import torch
        from omni.usd import get_context
        from simulation.isaaclab.stair_course import geometry_batch as initial_batch
        from simulation.isaaclab.stair_policy import StairInputs
        from simulation.isaaclab.stair_smoke import USD
        from simulation.isaaclab.stair_train import complete_conditions, make_critic
        from simulation.isaaclab.stair_vector_collect import collect_vector_rollout, evaluate_vector_rollout
        from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
        from simulation.isaaclab.stair_vector_env import StairVectorEnv
        from simulation.isaaclab.stair_vector_trace import VectorStairTrace
        from simulation.policy.training_prep.stair_network import StairMeanPolicy

        torch.set_num_threads(1)
        torch.manual_seed(request["seed"])
        courses = initial_batch(request["count"])
        device = args.device
        actor = StairMeanPolicy().to(device)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        actor.load_state_dict(weights["mean_policy"], strict=True)
        model = Path(request["model"])
        policy = VectorStairInputs(model, len(courses), device)
        config = StairInputs(model, device, net=actor).cfg
        options = {}
        if "first_burst_speed_m_s" in request:
            from simulation.isaaclab.stair_approach_speed import FirstBurstTracker, configure_courses
            configure_courses(courses, request["first_burst_speed_m_s"])
            options["tracker_factory"] = FirstBurstTracker
        env = StairVectorEnv(courses, config, USD, device,
                             camera_factory=lambda cfg, count, device: VectorStairDepth(count, cfg, device), **options)
        axes = env.joints.verify_axes(env.robot, env.sim, get_context().get_stage(), env.robot_prim_path)
        trace_root = Path(request["output"]) / "partial-traces"
        trace = VectorStairTrace(trace_root, run_id=request["run_id"], seed=request["seed"], policy_mode=request["mode"])
        trace.checkpoint_sha256 = request["checkpoint_sha256"]
        trace.checkpoint_path = str(checkpoint)
        if request["mode"] == "ppo_sample":
            critic = make_critic(device)
            critic.load_state_dict(weights["critic"], strict=True)
            torch.manual_seed(request["seed"])
            batch, reports, metadata = collect_vector_rollout(
                env, courses, None, critic, weights["log_std"].to(device), actor, policy, trace=trace, reset_deltas=request.get("reset_deltas"),
                command_experiment=request.get("command_experiment"), heading_penalty=request.get("heading_penalty_enabled", False),
                training_identity=(request["seed"], request.get("command_experiment", {}).get("rollout", 0))
                if request.get("save_ppo_batch") else None,
            )
            if request.get("save_ppo_batch"):
                import numpy as np
                from simulation.isaaclab.stair_train import atomic_write
                data = {name: value.detach().cpu().numpy() for name, value in batch.items()}
                data["ppo_cuda_rng"] = torch.cuda.get_rng_state(args.device).numpy()
                atomic_write(args.job / "samples.npz", lambda stream: np.savez_compressed(stream, **data))
        else:
            reports, metadata = evaluate_vector_rollout(env, courses, actor, policy, trace=trace, command_experiment=request.get("command_experiment"))
        complete_conditions(reports, courses)
        metadata.update(physical_envs=len(courses), run_id=request["run_id"], seed=request["seed"],
                        partial_trace_index=str(trace_root / "best.json"), width_evaluation_dir=str(args.job))
        replace_json(args.job / "result.json", dict(request=request, metadata=metadata, reports=reports,
                                                  gpu=gpu, live_joint_axes=axes, optimizer_steps=0))
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
