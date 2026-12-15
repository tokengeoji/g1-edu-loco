# Author: Codex (IIC)
"""Run and record the single-environment Isaac stair task without optimization."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simulation.isaaclab.preflight import verify_gpu
from simulation.isaaclab.prepare_usd import LAYERS, PREFIX
from simulation.isaaclab.stair_course import Course, initial_batch
from simulation.policy.prepare import FILES

USD = Path("/workspace/unitree_model") / PREFIX / "g1_29dof_rev_1_0.usd"


def load_checkpoint_policy(path):
    import torch
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    contents = path.read_bytes()
    checkpoint = torch.load(BytesIO(contents), map_location="cpu", weights_only=True)
    net = StairMeanPolicy()
    net.load_state_dict(checkpoint["mean_policy"], strict=True)
    if any(not torch.isfinite(value).all().item() for value in net.parameters()):
        raise ValueError("Checkpoint mean-policy parameters contain nonfinite values")
    progress = checkpoint["progress"]
    metadata = dict(path=str(path.resolve()), sha256=sha256(contents).hexdigest(),
                    ppo_updates=progress["ppo_updates"], optimizer_steps=progress["optimizer_steps"])
    return net.eval(), metadata


def json_value(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, float):
        return value if abs(value) < float("inf") else None
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    return value


def write_json(path, value):
    with path.open("x") as out:
        json.dump(json_value(value), out, indent=2, allow_nan=False)
        out.write("\n")


def event(stream, run_id, tick, **data):
    record = dict(run_id=run_id, tick=tick, time_s=tick / 500, **data)
    stream.write(json.dumps(json_value(record), allow_nan=False, separators=(",", ":")) + "\n")


def run_episode(env, index, course, parent, limit, log_std):
    import numpy as np

    run_id = f"{parent.parent.name}-{index:02d}-{course.kind}-{round(course.rise_m * 1000):03d}mm"
    out = parent / run_id
    out.mkdir()
    result = dict(run_id=run_id, course=course.metadata(), optimizer_updates=0,
                  status="INVALID", sample_log_std=log_std)
    frames = []
    term_totals = defaultdict(float)
    all_surfaces = Counter()
    def exposure(state, stream):
        data = env.expose(state)
        if data is None:
            return
        image = {key: data.pop(key) for key in ("raw_m", "processed", "left_axial_m", "right_axial_m")}
        frames.append({k: np.asarray(v.cpu() if hasattr(v, "cpu") else v) for k, v in image.items()})
        event(stream, run_id, env.tick, valid_pixels=int(np.isfinite(image["raw_m"]).sum()), **data)

    try:
        state = env.reset(course, index)
        write_json(out / "reset.json", dict(run_id=run_id, tick=0, time_s=0., state=state,
                                            lane_y_m=env.lane, body_mass_kg=env.mass_kg))
        with (out / "depth.jsonl").open("x") as depth, (out / "policy.jsonl").open("x") as policy, \
                (out / "physics.jsonl").open("x") as physics:
            exposure(state, depth)
            for inference_id in range(limit):
                action_tick = env.tick
                t_start = perf_counter()
                action = env.act(state, log_std)
                action["inference_wall_ms"] = (perf_counter() - t_start) * 1000
                terms = defaultdict(float)
                for _ in range(10):
                    step = env.integrate(state, action)
                    event(physics, run_id, step["candidate_tick"], inference_id=inference_id, **step)
                    for key, value in step["reward_terms"].items():
                        terms[key] += value
                    if step["accepted"]:
                        state = step["candidate"]
                        all_surfaces.update(f"{c['foot']}:{c['surface']}" for c in step["foot_contacts"])
                        exposure(state, depth)
                    if env.outcome:
                        break
                event(policy, run_id, action_tick, inference_id=inference_id, reward_terms=terms,
                      reward=sum(terms.values()), outcome=env.outcome, end_tick=env.tick, **action)
                for key, value in terms.items():
                    term_totals[key] += value
                if env.outcome:
                    break

        outcome = env.outcome or "smoke_step_budget"
        result.update(status="RECORDED", outcome=outcome, task_terminal=env.outcome is not None,
                      accepted_ticks=env.tick, candidate_ticks=step["candidate_tick"],
                      policy_steps=inference_id + 1, depth_frames=len(frames),
                      requested_policy_step_budget=limit, last_accepted_time_s=env.tick / 500,
                      last_accepted_state=state, rejected_candidate=step if not step["accepted"] else None,
                      terminal_bootstrap_value=0. if env.outcome else None,
                      reward_terms=term_totals, reward=sum(term_totals.values()),
                      support=env.tracker.report(), foot_contact_points_by_surface=all_surfaces)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if frames:
            np.savez_compressed(out / "depth_frames.npz",
                                **{key: np.stack([frame[key] for frame in frames]) for key in frames[0]})
        write_json(out / "summary.json", result)
    return result


def main():
    import torch
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New session directory")
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    parser.add_argument("--policy-checkpoint", type=Path, help="Use the policy from a saved PPO checkpoint")
    parser.add_argument("--case", action="append", help="For example up:.05 or continuous:.15")
    parser.add_argument("--initial-batch", action="store_true", help="Run the fixed 20 slots sequentially")
    parser.add_argument("--policy-steps", type=int, default=65, help="Per-course smoke budget")
    parser.add_argument("--sample-log-std", type=float, help="Optional diagnostic Gaussian sampling")
    parser.add_argument("--seed", type=int, default=31001)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.device != "cuda:0" or not args.headless or not args.enable_cameras:
        parser.error("Use --headless --enable_cameras --device cuda:0")
    if not Path("/.dockerenv").is_file() or args.policy_steps < 1:
        parser.error("Run in the prepared container with a positive smoke budget")
    if args.case and args.initial_batch:
        parser.error("Select --case or --initial-batch")
    cases = args.case or ["up:.05", "down:.05", "continuous:.05"]
    courses = initial_batch(20) if args.initial_batch else [Course(kind, float(rise))
               for kind, rise in (case.split(":") for case in cases)]
    query = "uuid,name,pci.bus_id,driver_version,memory.total"
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"], text=True)
    expected_gpu = Path("/workspace/.jsj-g1-gpu-uuid").read_text().strip()
    count = torch.cuda.device_count()
    gpu = verify_gpu(expected_gpu, smi, count, torch.cuda.get_device_name(0) if count == 1 else "")
    for name, expected in LAYERS.items():
        if sha256((USD.parent / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"USD layer checksum mismatch: {name}")
    args.output.mkdir(parents=True)
    report = dict(status="INVALID", optimizer_updates=0)
    app = None
    try:
        net = checkpoint = None
        if args.policy_checkpoint is not None:
            net, checkpoint = load_checkpoint_policy(args.policy_checkpoint)
        app = AppLauncher(args).app
        import omni.usd
        from simulation.isaaclab.stair_env import ROBOT_PATH, StairEnv
        from simulation.isaaclab.stair_policy import StairInputs

        torch.manual_seed(args.seed)
        policy = StairInputs(args.model, args.device, net=net)
        env = StairEnv(courses, policy, USD, args.device)
        axes = env.joints.verify_axes(env.robot, env.sim, omni.usd.get_context().get_stage(), ROBOT_PATH)
        write_json(args.output / "manifest.json", dict(
            source_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                                  text=True).strip(),
            source_files_sha256={name: sha256((ROOT / "simulation/isaaclab" / name).read_bytes()).hexdigest()
                                 for name in ("stair_smoke.py", "stair_env.py", "stair_contacts.py",
                                              "stair_course.py", "stair_policy.py")},
            argv=sys.argv, started_utc=datetime.now(timezone.utc).isoformat(), gpu=gpu, seed=args.seed,
            isaac_sim=Path("/isaac-sim/VERSION").read_text().strip(), torch=torch.__version__,
            isaac_lab=Path("/workspace/isaaclab/VERSION").read_text().strip(),
            usd=str(USD), usd_layers_sha256=LAYERS, model=str(args.model), reference_files_sha256=FILES,
            weights_sha256=FILES if checkpoint is None else {"mean_policy_checkpoint": checkpoint["sha256"]},
            policy_checkpoint=checkpoint,
            joints=env.joints.contract(), live_joint_axes=axes, optimizer_updates=0,
            terrain_collision_inventory=env.terrain_collision_inventory, excluded_foot_links=env.excluded_foot_links,
            physics_hz=500, policy_hz=50, depth_hz=30, camera="RTX dual axial depth / 6 mm agreement",
            hardware_unknown=["coupled waist/ankle envelope", "torque-speed curve", "thermal/current/voltage",
                              "shoe friction", "D435i calibration/noise/transport", "solver warm-start rollback"],
            courses=[course.metadata() for course in courses],
        ))
        log_std = None if args.sample_log_std is None else torch.full((29,), args.sample_log_std, device=args.device)
        outcomes = []
        with torch.inference_mode():
            for index, course in enumerate(courses):
                result = run_episode(env, index, course, args.output, args.policy_steps, log_std)
                outcomes.append({key: result[key] for key in
                                 ("run_id", "outcome", "accepted_ticks", "policy_steps", "depth_frames")})
                print(json.dumps(outcomes[-1]), flush=True)
        report.update(status="SMOKE_RECORDED", episodes=outcomes)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(args.output / "session.json", report)
        if app is not None:
            # All telemetry is synchronous and closed. Kit's Replicator stop
            # can block in this headless build even without an active writer.
            app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
