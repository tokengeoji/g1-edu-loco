# Author: Codex
"""Train G1 on independent four-step ascent and descent lanes at 17 x 33 cm."""

import argparse
import json
import math
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from time import monotonic

from simulation.isaaclab.stair_sequential import DIRECTIONS, GOING_M, HORIZON_S, RISE_M, STEPS, panel

ROOT = Path(__file__).resolve().parents[2]
MODULE = "simulation.isaaclab.stair_sequential_train"
LANES = 288
ANCHOR_COEF = .005
PERIOD = 25
MAX_UPDATES = 500
STEPS_PER_UPDATE = 420
MAIN_RUN = Path("/workspace/runs/g1-stair-17x33-gpu0")
LOSS_FIELDS = ("policy_loss", "value_loss", "entropy", "approx_kl", "post_update_exact_kl", "explained_variance")


def setup():
    from simulation.isaaclab.stair_domain import PROFILES

    for key in tuple(os.environ):
        if key.startswith("G1_STAIR_"):
            del os.environ[key]
    os.environ.update(
        G1_STAIR_DOMAIN_PROFILE=",".join(PROFILES[1:]),
        G1_STAIR_LANE_LAYOUT="compact-yz-v1",
        G1_STAIR_OBS_NOISE="sequential",
        G1_STAIR_CRITIC_CONTEXT="contact-terrain-v1",
        G1_STAIR_TARGET_LIMIT="position-only",
    )


def verify_parent(path):
    from simulation.isaaclab.stair_verification import file_digest

    records = ROOT / "docs/experiments/2026-12-13-stable-100/ascent-diagnosis/source-checks.json"
    reference, = [row for row in json.loads(records.read_text()) if row["policy"] == "ppo50"]
    fixed = path.with_name("fixed-000050.json")
    hashes = dict(ppo50_sha256=file_digest(path), fixed_sha256=file_digest(fixed))
    if (hashes["ppo50_sha256"] != reference["checkpoint_sha256"]
            or hashes["fixed_sha256"] != reference["fixed_sha256"]):
        raise ValueError("PPO 50 checkpoint or evaluation receipt SHA-256 mismatch")
    receipt = json.loads(fixed.read_text())
    if receipt["update"] != 50 or receipt["checkpoint_sha256"] != hashes["ppo50_sha256"]:
        raise ValueError("PPO 50 receipt does not identify the checkpoint")
    return hashes


def provenance(args):
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    return dict(commit=commit, python=sys.executable, script=str(Path(__file__).resolve()),
                job=args.job, seed=args.seed, lanes=args.num_envs, **verify_parent(args.ppo50))


def gpu_sample():
    line = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=pci.bus_id,utilization.gpu,memory.used,memory.total",
         "--format=csv,noheader,nounits"], text=True)
    pci, utilization, used, total = [x.strip() for x in line.split(",")]
    if pci != "00000000:19:00.0":
        raise RuntimeError(f"Unexpected GPU at {pci}")
    return dict(gpu_utilization_pct=int(utilization), device_used_mib=int(used), device_total_mib=int(total))


def worker(args):
    import torch
    from isaaclab.app import AppLauncher

    from simulation.isaaclab.stair_policy import load_config
    from simulation.isaaclab.stair_sequential import (
        POSITION_LIMIT_TICKS, POSITION_MARGIN_RAD, TORQUE_SPEED_LIMIT_TICKS, SequentialTracker,
    )
    from simulation.isaaclab.stair_smoke import USD
    from simulation.isaaclab.stair_train import check_runtime, replace_json
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    courses = panel(args.stage, args.num_envs)
    args.source = provenance(args)
    args.source["gpu"] = check_runtime()
    print(json.dumps(args.source), flush=True)
    replace_json(args.output / "source.json", args.source)
    app = AppLauncher(headless=True, enable_cameras=True, device="cuda:0").app
    try:
        from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
        from simulation.isaaclab.stair_vector_env import StairVectorEnv

        torch.manual_seed(args.seed)
        torch.set_num_threads(1)
        policy = VectorStairInputs(args.model, len(courses), "cuda:0")
        actor = StairMeanPolicy(args.model).cuda()
        env = StairVectorEnv(
            courses,
            load_config(args.model),
            USD,
            "cuda:0",
            tracker_factory=SequentialTracker,
            camera_factory=lambda cfg, n, dev: VectorStairDepth(n, cfg, dev),
        )
        env.evaluation_identity = (args.seed, 0)
        env.joints.verify_axes(env.robot, env.sim, env.stage, env.robot_prim_path)
        if args.job == "parity":
            from simulation.isaaclab.stair_sequential_parity import compare_physx, verify_live_lane_resets
            actor.load_state_dict(torch.load(args.ppo50, map_location="cpu", weights_only=True)["mean_policy"])
            resets = verify_live_lane_resets(env, policy, args.seed)
            torch.manual_seed(args.seed)
            report = compare_physx(env, policy, actor, args.seed)
            report.update(lane_resets=resets, source=args.source, optimizer_updates=0)
            replace_json(args.output / "physx-parity.json", report)
        else:
            replace_json(
                args.output / "hardware.json",
                dict(
                    target="Unitree G1 EDU 29-DoF",
                    mode_machine=5,
                    dds="unitree_hg",
                    command="rt/lowcmd",
                    command_fields=["q", "dq", "tau", "kp", "kd"],
                    pc2="Jetson Orin NX",
                    physics_hz=500,
                    policy_hz=50,
                    depth_hz=30,
                    action_delay_ms=[0, 20],
                    position_trip_urdf_bounds_rad=env.position_trip_bounds.T.tolist(),
                    position_trip_immediate_excess_rad=POSITION_MARGIN_RAD,
                    position_limit_ticks=POSITION_LIMIT_TICKS,
                    torque_speed_limit_ticks=TORQUE_SPEED_LIMIT_TICKS,
                    **env.joints.contract(),
                ),
            )
            run_stage(args, env, courses, actor, policy)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)


def evaluation_counts(rows, courses):
    shapes = {k: dict(lanes=0, destination=0, success=0) for k in DIRECTIONS}
    hardware = dict(total=0, position=0, torque=0, speed=0)
    kinds = {"position_rad": "position", "actuator_torque_nm": "torque", "velocity_rad_s": "speed"}
    for row, course in zip(rows, courses, strict=True):
        shape = shapes[course.kind]
        shape["lanes"] += 1
        shape["destination"] += int(row["support"]["destination"])
        shape["success"] += int(row["success"])
        if row["outcome"] == "hardware_limit_exceeded":
            hardware["total"] += 1
            for kind in {v["kind"] for v in row["rejected_candidate"]["violations"]}:
                hardware[kinds[kind]] += 1
    return {"course_counts": shapes, "hardware_terminations": hardware}


def evaluate(args, env, courses, actor, policy, capture=False):
    from collections import defaultdict

    import numpy as np
    import torch

    from simulation.isaaclab.stair_sequential_metrics import evaluation_metrics
    from simulation.isaaclab.stair_vector_collect import evaluate_vector_rollout

    start = monotonic()
    arrays = defaultdict(list)

    def observe(action):
        selected = action["episode_tick"] % 500 == 0
        if np.any(selected):
            for key in ("slot", "body_history", "depth_history", "raw_action"):
                value = action[key][selected]
                arrays[key].append(value.cpu().numpy() if torch.is_tensor(value) else value)

    with torch.no_grad(), torch.random.fork_rng(devices=[0]):
        torch.manual_seed(args.seed)
        rows, meta = evaluate_vector_rollout(
            env, courses, actor, policy, on_action=observe if capture else None
        )
    groups = defaultdict(list)
    for row, course in zip(rows, courses, strict=True):
        row["scheduled_steps"] = len(course.up_treads) + len(course.down_treads)
        groups[(course.rise_m, course.going_m, course.kind)].append(row)
    result = []
    for (rise, going, kind), group in groups.items():
        levels = [row["support"]["max_step_reached"] for row in group]
        result.append(
            {
                "rise": rise,
                "going": going,
                "kind": kind,
                "lanes": len(group),
                "first": np.mean(np.array(levels) > 0),
                "fraction": sum(levels) / sum(row["scheduled_steps"] for row in group),
                "success": np.mean([row["success"] for row in group]),
            }
        )
    return {
        "action": "mean",
        "optimizer_updates": 0,
        "lanes": len(courses),
        "seconds": monotonic() - start,
        "transitions": sum(row["policy_steps"] for row in rows),
        **gpu_sample(),
        **evaluation_metrics(rows, courses),
        "mean_return": np.mean([row["reward"] for row in rows]),
        "groups": result,
        "successes": meta["successful_lanes"],
        "frames": meta["depth_exposures"],
        "outcomes": [dict(outcome=r["outcome"], reward=r["reward"], **r["support"]) for r in rows],
        **evaluation_counts(rows, courses),
    }, arrays


def save_samples(root, ck, index, arrays):
    import numpy as np

    from simulation.isaaclab.stair_train import atomic_write, replace_json
    from simulation.isaaclab.stair_verification import file_digest

    samples = root / f"fixed-inputs-{index:06}.npz"
    sha = file_digest(ck)
    atomic_write(
        samples,
        lambda f: np.savez_compressed(
            f, checkpoint_sha256=sha, **{k: np.concatenate(v) for k, v in arrays.items()}
        ),
    )
    replace_json(root / f"fixed-{index:06}.json", {"policy_inputs_sha256": file_digest(samples)})


def export(args, index):
    from runpy import run_path
    from simulation.isaaclab.stair_stable_train import checkpoint
    from simulation.isaaclab.stair_verification import file_digest

    root = args.output
    sha = file_digest(checkpoint(root, index))
    export_checkpoint = run_path(str(ROOT / "docs/experiments/2026-12-13-stable-100/export_best.py"))[
        "export_checkpoint"
    ]
    out = root / "final-onnx"
    if out.exists():
        if json.loads((out / "parity.json").read_text())["checkpoint_sha256"] != sha:
            raise ValueError("Export checkpoint mismatch")
        return
    best = {"update": index, "checkpoint_sha256": sha}
    export_checkpoint(
        root,
        out,
        args.model / "params/env.yaml",
        best,
        [best],
        expected_lanes=args.num_envs,
        selection_order=["min_completion", "mean_completion", "earlier_update"],
    )


def select_policy(evaluation, index, streak, best):
    rates = [evaluation["directions"][kind]["completion_rate"] for kind in DIRECTIONS]
    if not all(0 <= rate <= 1 for rate in rates):
        raise ValueError("Invalid completion rate")
    score = [min(rates), sum(rates) / len(rates)]
    if best is None or score > best["score"]:
        best = dict(update=index, score=score)
    passed = score[0] >= .80
    streak = streak + 1 if passed else 0
    evaluation.update(passed=passed, streak=streak, best=best)
    return streak, best


def stop_reason(index, streak):
    if streak >= 2:
        return "target_met"
    if index >= MAX_UPDATES:
        return "target_not_met"
    return None


def publish_links(root, index, best):
    for name, update in (("latest", index), ("best", best["update"])):
        target = root / f"update-{update:06}.pt"
        if not target.is_file():
            raise FileNotFoundError(target)
        pending = root / f".{name}.pending"
        pending.unlink(missing_ok=True)
        pending.symlink_to(target.name)
        pending.replace(root / f"{name}.pt")


def restore(saved, actor, critic, scale, opt):
    import torch
    from simulation.isaaclab.stair_ppo_optimizer import restore_ppo_optimizer

    actor.load_state_dict(saved["mean_policy"])
    critic.load_state_dict(saved["critic"])
    with torch.no_grad():
        scale.copy_(saved["log_std"])
    restore_ppo_optimizer(opt, saved["optimizer"], actor, critic, scale)
    state = opt.state_dict()
    if state["param_groups"] != saved["optimizer"]["param_groups"] or not state["state"]:
        raise ValueError("Adam parameter groups changed or moments absent")
    for loaded, expected in ((actor.state_dict(), saved["mean_policy"]), (critic.state_dict(), saved["critic"]),
                             (scale, saved["log_std"]), (state["state"], saved["optimizer"]["state"])):
        torch.testing.assert_close(loaded, expected, check_device=False, rtol=0, atol=0)
    print(f"Verified exact Actor, Critic, log_std and {len(state['state'])} Adam states", flush=True)


def baseline(args, env, courses, actor, policy):
    from simulation.isaaclab.stair_train import replace_json

    path = args.output / "baseline.json"
    identity = dict(selected="ppo50", seed=args.seed, lanes=len(courses), courses=course_config(),
                    ppo50_sha256=args.source["ppo50_sha256"], fixed_sha256=args.source["fixed_sha256"])
    if path.exists():
        previous = json.loads(path.read_text())
        if any(previous[k] != v for k, v in identity.items()) or previous["optimizer_updates"] != 0:
            raise ValueError("Baseline identity differs from the requested run")
        return
    print("Evaluating the PPO 50 mean on 288 lanes before the first update", flush=True)
    result, _ = evaluate(args, env, courses, actor, policy)
    result.update(identity, update=0, streak=0, counts_for_streak=False, commit=args.source["commit"])
    replace_json(path, result)
    print(f"Baseline: {result['course_counts']}", flush=True)


def run_stage(args, env, courses, actor, policy):
    import numpy as np
    import torch

    from simulation.isaaclab.stair_sequential_collect import SequentialCollector
    from simulation.isaaclab.stair_sequential_physics import SequentialPhysics
    from simulation.isaaclab.stair_stable_train import checkpoint, save_update
    from simulation.isaaclab.stair_train import PPOUpdateRejected, make_critic, ppo_update, replace_json
    from simulation.isaaclab.stair_verification import actor_digest

    root = args.output
    ref = deepcopy(actor).eval().requires_grad_(False)
    critic = make_critic("cuda:0")
    scale = torch.nn.Parameter(torch.empty(29, device="cuda"))
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters(), scale], lr=3e-5)
    checkpoints = sorted(root.glob("update-*.pt"))
    smoke = args.job == "smoke"
    index = streak = 0
    best = None
    ratios = []
    if checkpoints and smoke:
        raise ValueError("Use a new output directory for a two-update smoke test")
    saved = torch.load(checkpoints[-1] if checkpoints else args.ppo50, map_location="cpu", weights_only=True)
    if checkpoints:
        previous = saved["metrics"]
        index = previous["update"]
        if (previous.get("courses") != course_config() or previous["lanes"] != len(courses)
                or index % PERIOD or previous["seed"] != args.seed or previous["job"] != "stage"
                or checkpoints[-1] != checkpoint(root, index)):
            raise ValueError("Checkpoint does not match the fixed four-step run")
        streak, best, ratios = previous["streak"], previous["best"], previous["ratios"]
        publish_links(root, index, best)
    restore(saved, actor, critic, scale, opt)
    if checkpoints:
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
    elif not smoke:
        baseline(args, env, courses, actor, policy)
    del saved
    collector = SequentialCollector(SequentialPhysics(env), policy)
    while not stop_reason(index, streak):
        if index % PERIOD == 0:
            collector.reset(args.seed, 3 * (index + 1))
        index += 1
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        print(f"Collecting update {index} on {len(courses)} lanes", flush=True)
        batch, meta = collector.collect(critic, scale, actor, steps=STEPS_PER_UPDATE)
        torch.cuda.synchronize()
        collection_seconds = monotonic() - start
        if meta["transitions"] != len(courses) * STEPS_PER_UPDATE or meta["engine_ticks"] != STEPS_PER_UPDATE * 10:
            raise RuntimeError("Incomplete fixed-width on-policy batch")
        if not torch.stack([torch.isfinite(batch[k]).all() for k in (
                "raw_action", "old_log_prob", "value", "next_value", "reward", "advantage", "returns")]).all():
            raise FloatingPointError("Nonfinite PPO rollout")
        result = float(batch["reward"].double().sum())
        delta = abs(sum(meta["reward_sums"].values()) - result)
        if not math.isfinite(delta) or delta > 1e-4 * len(courses):
            raise RuntimeError("Rollout reward disagrees with nine-term ledger")
        then = monotonic()
        for attempt in range(3):
            try:
                stats = ppo_update(actor, critic, scale, opt, batch, official_reference=ref, anchor_coef=ANCHOR_COEF)
                break
            except PPOUpdateRejected:
                if attempt == 2:
                    raise
                # The rollback restores RNG and Adam. Retry the same data with a fresh permutation.
                torch.rand((), device=scale.device)
        torch.cuda.synchronize()
        ppo_seconds = monotonic() - then
        ratio = stats.get("official_anchor_to_abs_policy_loss")
        ratios = (ratios + [ratio])[-10:] if ratio is not None else []
        median = float(np.median(ratios)) if len(ratios) == 10 else None
        if not all(math.isfinite(stats[k]) for k in (*LOSS_FIELDS[:-1], "official_anchor_loss", "grad_norm")):
            raise FloatingPointError("Nonfinite PPO update")
        if not torch.stack([torch.isfinite(t).all() for g in opt.param_groups for p in g["params"]
                            for t in (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])]).all():
            raise FloatingPointError("Nonfinite PPO parameter or Adam state")
        metrics = dict(
            update=index, stage=1, job=args.job, seed=args.seed, commit=args.source["commit"],
            courses=course_config(), lanes=len(courses), seconds=monotonic() - start,
            collection_seconds=collection_seconds, ppo_seconds=ppo_seconds, ppo_attempts=attempt + 1,
            reward_per_lane_window=result / len(courses), reward_sum_abs_error=delta,
            ratios=ratios, anchor_median10=median, anchor_above_20pct=median is not None and median > .20,
            peak_torch_mib=torch.cuda.max_memory_allocated() // 2**20,
            **gpu_sample(), **meta, **stats,
        )
        metrics["transitions_per_second"] = metrics["transitions"] / metrics["seconds"]
        del batch, meta
        if index % PERIOD == 0:
            print(f"Evaluating update {index}", flush=True)
            evaluation, arrays = evaluate(args, env, courses, actor, policy, capture=True)
            evaluation.update(update=index, commit=args.source["commit"], loss_source="preceding_training_update",
                              **{key: metrics[key] for key in LOSS_FIELDS})
            streak, best = select_policy(evaluation, index, streak, best)
            print(f"Evaluation {index}: {evaluation['course_counts']} streak={streak}", flush=True)
        metrics.update(streak=streak, best=best)
        if index % PERIOD == 0 or (smoke and index == 2):
            metrics["after"] = {"actor": actor_digest(actor.state_dict())}
            ck = checkpoint(root, index)
            save_update(ck, actor, critic, scale, opt, metrics)
            if not smoke:
                if best["update"] == index:
                    save_samples(root, ck, index, arrays)
                del arrays
                replace_json(root / f"eval-{index:06}.json", evaluation)
                publish_links(root, index, best)
        replace_json(root / f"update-{index:06}.json", metrics)
        print(f"stage 1 update {index} {metrics['transitions']} transitions in {metrics['seconds']:.1f}s "
              f"(collect {collection_seconds:.1f}s, PPO {ppo_seconds:.1f}s), "
              f"hardware {metrics['hardware_terminations']}", flush=True)
        if smoke and index == 2:
            return
    reason = stop_reason(index, streak)
    if reason == "target_met":
        export(args, best["update"])
    replace_json(root / "stage-1-complete.json", dict(update=index, stage=1, status=reason, best=best,
                                                      streak=streak, exported=reason == "target_met"))
    print(f"Stopped at {index}: {reason}", flush=True)


def supervise(args):
    import fcntl

    with (args.output / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_course_config(args.output)
        args.lock_fd = lock.fileno()
        run_training(args)


def run_training(args):
    root = args.output
    marker = root / "stage-1-complete.json"
    if marker.exists():
        return
    log = root / "stage-1.log"
    with log.open("a") as stream:
        child = subprocess.run(
            [sys.executable, "-u", "-m", MODULE, "--ppo50-init", "--output", str(root),
             "--ppo50", str(args.ppo50), "--model", str(args.model), "--seed", str(args.seed),
             "--num-envs", str(args.num_envs), "--job", "stage"],
            check=False, stdout=stream, stderr=subprocess.STDOUT, pass_fds=(args.lock_fd,),
        )
    if child.returncode or not marker.exists():
        raise RuntimeError(f"Training stopped. See {log}")


def course_config():
    return dict(directions=list(DIRECTIONS), steps=STEPS, rise_m=RISE_M, going_m=GOING_M,
                horizon_s=HORIZON_S, assignment="alternating", reward="nine-v1", anchor_coef=ANCHOR_COEF)


def verify_course_config(root):
    """Refuse old multi-stage output even when its first stage has the same lane count."""
    path = root / "courses.json"
    expected = course_config()
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError("Output directory has a different stair configuration")
    else:
        if any(root.glob("*.pt")) or any(root.glob("*.json")):
            raise ValueError("Use a new directory for the fixed four-step run")
        with path.open("x") as stream:
            json.dump(expected, stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ppo50-init", action="store_true", required=True)
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    parser.add_argument(
        "--ppo50", type=Path, default=Path("/workspace/runs/g1-stable-step-100/update-000050.pt")
    )
    parser.add_argument("--seed", type=int, default=31001)
    parser.add_argument("--num-envs", type=int, default=LANES)
    parser.add_argument("--job", choices=["stage", "parity", "smoke"])
    parser.add_argument("--stage", type=int, choices=[1], default=1)
    args = parser.parse_args()
    required = 4 if args.job == "parity" else LANES
    if args.num_envs != required:
        parser.error(f"This job requires exactly {required} lanes")
    if args.job in ("parity", "smoke"):
        if args.output is None or args.output.resolve() == MAIN_RUN:
            parser.error("Use a separate validation output directory")
    args.output = args.output or MAIN_RUN
    setup()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.job:
        verify_course_config(args.output)
        worker(args)
    else:
        supervise(args)


if __name__ == "__main__":
    main()
