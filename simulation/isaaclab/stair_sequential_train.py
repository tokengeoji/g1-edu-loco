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


def full_input_memory_mib(width):
    # While stacking a complete rollout, the collector retains both
    # the per-decision inputs and their stacks, including inactive rows.
    return math.ceil(2 * HORIZON_S * 50 * width * (768 + 8 * 18 * 32 + 792) * 4 / 2**20)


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
    check_runtime()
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
            report["lane_resets"] = resets
            replace_json(args.output / "physx-parity.json", report)
        elif args.job == "probe":
            from simulation.isaaclab.stair_train import make_critic
            from simulation.isaaclab.stair_vector_collect import collect_vector_rollout

            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            if free // 2**20 < full_input_memory_mib(args.num_envs):
                replace_json(
                    args.output / f"probe-{args.num_envs}.json",
                    {
                        "lanes": args.num_envs,
                        "device_free_mib": free // 2**20,
                        "device_used_mib": (total - free) // 2**20,
                        "trials": [],
                    },
                )
                return
            critic = make_critic("cuda:0")
            scale = torch.full((29,), math.log(0.1), device="cuda")
            rows = []
            for steps in (3, 20):
                start = monotonic()
                batch, _, meta = collect_vector_rollout(
                    env, courses, steps, critic, scale, actor, policy, domain_identity=(args.seed, 0)
                )
                torch.cuda.synchronize()
                seconds = monotonic() - start
                rows.append(
                    {"transitions": len(batch["reward"]), "ticks": meta["engine_ticks"], "seconds": seconds}
                )
                del batch
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            r = rows[-1]
            replace_json(
                args.output / f"probe-{args.num_envs}.json",
                {
                    "lanes": args.num_envs,
                    "lane_ticks_per_second": r["transitions"] * 10 / r["seconds"],
                    "trials": rows,
                    "device_used_mib": (total - free) // 2**20,
                    "device_free_mib": free // 2**20,
                },
            )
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

    from simulation.isaaclab.stair_vector_collect import evaluate_vector_rollout

    arrays = defaultdict(list)

    def observe(action):
        selected = action["episode_tick"] % 500 == 0
        if np.any(selected):
            for key in ("slot", "body_history", "depth_history", "raw_action"):
                value = action[key][selected]
                arrays[key].append(value.cpu().numpy() if torch.is_tensor(value) else value)

    with torch.random.fork_rng(devices=[0]):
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
        "mean_return": np.mean([row["reward"] for row in rows]),
        "groups": result,
        "successes": meta["successful_lanes"],
        "frames": meta["depth_exposures"],
        "outcomes": [dict(outcome=r["outcome"], reward=r["reward"], **r["support"]) for r in rows],
        **evaluation_counts(rows, courses),
    }, arrays


def export(args, ck, index, arrays):
    from runpy import run_path

    import numpy as np

    from simulation.isaaclab.stair_train import atomic_write, replace_json
    from simulation.isaaclab.stair_verification import file_digest

    root = args.output
    samples = root / f"fixed-inputs-{index:06}.npz"
    sha = file_digest(ck)
    atomic_write(
        samples,
        lambda f: np.savez_compressed(
            f, checkpoint_sha256=sha, **{k: np.concatenate(v) for k, v in arrays.items()}
        ),
    )
    replace_json(root / f"fixed-{index:06}.json", {"policy_inputs_sha256": file_digest(samples)})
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
        selection_order=["stage_promotion"],
    )


def run_stage(args, env, courses, actor, policy):
    import numpy as np
    import torch

    from simulation.isaaclab.stair_ppo_optimizer import restore_ppo_optimizer, split_official_optimizer
    from simulation.isaaclab.stair_sequential_collect import SequentialCollector
    from simulation.isaaclab.stair_sequential_physics import SequentialPhysics
    from simulation.isaaclab.stair_stable_train import checkpoint, save_update
    from simulation.isaaclab.stair_train import (
        INITIAL_STD,
        PPOUpdateRejected,
        make_critic,
        ppo_update,
        replace_json,
    )
    from simulation.isaaclab.stair_verification import actor_digest, file_digest

    root = args.output
    ref = deepcopy(actor).eval().requires_grad_(False)
    critic = make_critic("cuda:0")
    scale = torch.nn.Parameter(torch.full((29,), math.log(INITIAL_STD), device="cuda"))
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters(), scale], lr=3e-5)
    checkpoints = sorted(root.glob("update-*.pt"))
    index = 0
    streak = 0
    ratios = []
    saved = None
    if checkpoints:
        saved = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
        previous = saved["metrics"]
        index = previous["update"]
        if previous.get("courses") != course_config() or previous["lanes"] != len(courses):
            raise ValueError("Checkpoint does not match the fixed four-step run")
        streak = previous["streak"]
        ratios = previous["ratios"]
    else:
        baseline = root / "baseline.json"
        ppo_digest = file_digest(args.ppo50)
        source = json.loads(args.ppo50.with_name("fixed-000050.json").read_text())
        if source["checkpoint_sha256"] != ppo_digest:
            raise ValueError("PPO 50 checkpoint differs from its evaluation receipt")
        parent = torch.load(args.ppo50, map_location="cpu", weights_only=True)
        if not baseline.exists() and args.ppo50_init:
            replace_json(baseline, dict(selected="ppo50", selection="explicit", seed=args.seed,
                                       lanes=len(courses), ppo50_sha256=ppo_digest))
        if not baseline.exists():
            print(f"Evaluating public Stair at 17x33 on {len(courses)} lanes", flush=True)
            public, _ = evaluate(args, env, courses, actor, policy)
            print(f"Public mean return {public['mean_return']:.3f}. Evaluating PPO 50.", flush=True)
            actor.load_state_dict(parent["mean_policy"])
            ppo, _ = evaluate(args, env, courses, actor, policy)
            winner = "ppo50" if ppo["mean_return"] > public["mean_return"] else "official"
            replace_json(
                baseline,
                {
                    "official": public,
                    "ppo50": ppo,
                    "selected": winner,
                    "lanes": len(courses),
                    "seed": args.seed,
                    "ppo50_sha256": ppo_digest,
                },
            )
        record = json.loads(baseline.read_text())
        if record["seed"] != args.seed or record["ppo50_sha256"] != ppo_digest:
            raise ValueError("Baseline source or seed changed")
        if args.ppo50_init and record["selected"] != "ppo50":
            raise ValueError("Existing baseline selects a different policy")
        print(f"Selected {record['selected']} for stage 1", flush=True)
        if record["selected"] == "ppo50":
            saved = parent
        else:
            actor.load_state_dict(ref.state_dict())
    if saved is None:
        split_official_optimizer(opt, actor, critic, scale, fresh=True, warmup_updates=20)
    else:
        actor.load_state_dict(saved["mean_policy"])
        critic.load_state_dict(saved["critic"])
        with torch.no_grad():
            scale.copy_(saved["log_std"])
        restore_ppo_optimizer(opt, saved["optimizer"], actor, critic, scale)
        if checkpoints:
            torch.set_rng_state(saved["torch_rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
    coef = 0.005
    # If export was interrupted, repeat the deterministic evaluation at the saved boundary.
    at_promotion = bool(checkpoints and previous["stage"] == args.stage and streak >= 2)
    collector = SequentialCollector(SequentialPhysics(env), policy)
    if not at_promotion:
        collector.reset(args.seed, 3 * (index + 1))
    while True:
        arrays = None
        if not at_promotion:
            index += 1
            warm = opt.param_groups[0]["warmup_remaining"] > 0
            actor.requires_grad_(not warm)
            scale.requires_grad_(not warm)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = monotonic()
            batch, meta = collector.collect(critic, scale, actor, steps=420)
            torch.cuda.synchronize()
            collection_seconds = monotonic() - start
            if meta["transitions"] != len(courses) * 420 or meta["engine_ticks"] != 4200:
                raise RuntimeError("Incomplete fixed-width on-policy batch")
            then = monotonic()
            for attempt in range(3):
                try:
                    stats = ppo_update(
                        actor, critic, scale, opt, batch, official_reference=ref, anchor_coef=coef
                    )
                    break
                except PPOUpdateRejected:
                    if attempt == 2:
                        raise
                    # The native rollback restores RNG as well as Adam and weights.
                    # Give the same sealed transitions a fresh minibatch permutation.
                    torch.rand((), device=scale.device)
            torch.cuda.synchronize()
            ppo_seconds = monotonic() - then
            result = float(batch["reward"].double().sum())
            ratio = stats.get("official_anchor_to_abs_policy_loss")
            ratios = (ratios + [ratio])[-10:] if ratio is not None else []
            median = float(np.median(ratios)) if len(ratios) == 10 else None
            if not math.isfinite(result) or any(
                not math.isfinite(stats[k])
                for k in (
                    "policy_loss",
                    "value_loss",
                    "post_update_exact_kl",
                    "official_anchor_loss",
                    "grad_norm",
                )
            ):
                raise FloatingPointError("Nonfinite PPO update")
            metrics = dict(
                update=index,
                stage=args.stage,
                courses=course_config(),
                lanes=len(courses),
                transitions=len(batch["reward"]),
                seconds=monotonic() - start,
                collection_seconds=collection_seconds,
                ppo_seconds=ppo_seconds,
                ppo_attempts=attempt + 1,
                reward_per_lane_window=result / len(courses),
                ratios=ratios,
                anchor_median10=median,
                anchor_above_20pct=median is not None and median > 0.20,
                device_used_mib=(torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) // 2**20,
                peak_torch_mib=torch.cuda.max_memory_allocated() // 2**20,
                **{k: meta[k] for k in ("engine_ticks", "start_tick", "end_tick", "depth_frames",
                                         "lane_exposures", "outcomes", "success_terminated",
                                         "hardware_terminations", "reward_sums")},
                **stats,
            )
            metrics["transitions_per_second"] = metrics["transitions"] / metrics["seconds"]
            if not math.isclose(sum(meta["reward_sums"].values()), result, rel_tol=0., abs_tol=1e-4 * len(courses)):
                raise RuntimeError("Rollout reward disagrees with six-term ledger")
            del batch, meta
            if index % 25 == 0:
                evaluation, arrays = evaluate(args, env, courses, actor, policy, capture=True)
                groups = evaluation["groups"]
                passed = all(
                    g["first"] >= 0.8 and g["fraction"] >= 0.65 and g["success"] >= 0.4 for g in groups
                )
                streak = streak + 1 if passed else 0
                at_promotion = streak >= 2
                evaluation.update(update=index, stage=args.stage, passed=bool(passed), streak=streak)
                replace_json(root / f"eval-{index:06}.json", evaluation)
                print(f"Evaluation {index}: {evaluation['course_counts']} {evaluation['hardware_terminations']}",
                      flush=True)
            metrics["streak"] = streak
            if index % 25 == 0 or (args.job == "smoke" and index == 2):
                metrics["after"] = {"actor": actor_digest(actor.state_dict())}
                save_update(checkpoint(root, index), actor, critic, scale, opt, metrics)
            replace_json(root / f"update-{index:06}.json", metrics)
            print(f"stage {args.stage} update {index} {metrics['transitions']} transitions in "
                  f"{metrics['seconds']:.1f}s (collect {collection_seconds:.1f}s, PPO {ppo_seconds:.1f}s), "
                  f"hardware {metrics['hardware_terminations']}", flush=True)
            if args.job == "smoke" and index == 2:
                return
            if index % 25 == 0 and not at_promotion:
                collector.reset(args.seed, 3 * (index + 1))
        if at_promotion:
            if arrays is None:
                _, arrays = evaluate(args, env, courses, actor, policy, capture=True)
            export(args, checkpoint(root, index), index, arrays)
            replace_json(root / f"stage-{args.stage}-complete.json", {"update": index, "stage": args.stage})
            return


def supervise(args):
    import fcntl

    with (args.output / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_course_config(args.output)
        run_training(args)


def run_training(args):
    from simulation.isaaclab.stair_train import replace_json

    root = args.output

    def launch(job, width):
        log = root / (f"probe-{width}.log" if job == "probe" else "stage-1.log")
        with log.open("a") as stream:
            child = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    MODULE,
                    "--ppo50-init" if args.ppo50_init else "--official-init",
                    "--output",
                    str(root),
                    "--ppo50",
                    str(args.ppo50),
                    "--model",
                    str(args.model),
                    "--seed",
                    str(args.seed),
                    "--num-envs",
                    str(width),
                    "--job",
                    job,
                ],
                check=False,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        return child.returncode, log

    def probe(width):
        path = root / f"probe-{width}.json"
        if not path.exists():
            code, log = launch("probe", width)
            if code or not path.exists():
                detail = log.read_text(errors="replace").lower()
                if "out of memory" in detail or "erroroutofdevicememory" in detail:
                    return None
                raise RuntimeError(f"Capacity probe failed. See {log}")
        measurement = json.loads(path.read_text())
        required_mib = full_input_memory_mib(width)
        measurement["full_rollout_input_min_mib"] = required_mib
        measurement["fits_full_rollout_inputs"] = required_mib <= measurement["device_free_mib"]
        replace_json(path, measurement)
        return measurement if measurement["fits_full_rollout_inputs"] else None

    if (root / "capacity.json").exists():
        width = json.loads((root / "capacity.json").read_text())["selected"]
        if width < 2 or width % 2 or (args.num_envs and width != args.num_envs):
            raise ValueError("Cached lane count does not match this run")
    elif args.num_envs:
        width = args.num_envs
        if width < 2 or width % 2:
            raise ValueError("Use equal numbers of up and down lanes")
        replace_json(root / "capacity.json", {"selected": width, "explicit": True})
    else:
        width = 72
        previous = probe(width)
        if previous is None:
            width = 36
            previous = probe(width)
        if previous is None:
            raise RuntimeError("A6000 has insufficient available capacity for 36 lanes")
        while True:
            larger = probe(width * 2)
            if larger is None or larger["lane_ticks_per_second"] < previous["lane_ticks_per_second"]:
                break
            width *= 2
            previous = larger
        upper = width * 2
        while upper - width > 36:
            candidate = 36 * ((upper + width) // 72)
            r = probe(candidate)
            if r is None or r["lane_ticks_per_second"] < previous["lane_ticks_per_second"]:
                upper = candidate
            else:
                width, previous = candidate, r
        replace_json(
            root / "capacity.json",
            {
                "selected": width,
                "measurement": previous,
                "criterion": "highest measured lane physics ticks/s, groups of 36 under current shared GPU load",
            },
        )
    marker = root / "stage-1-complete.json"
    if not marker.exists():
        code, log = launch("stage", width)
        if code or not marker.exists():
            raise RuntimeError(f"Training stopped. See {log}")


def course_config():
    return dict(directions=list(DIRECTIONS), steps=STEPS, rise_m=RISE_M, going_m=GOING_M,
                horizon_s=HORIZON_S, assignment="alternating")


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
    parser.add_argument("--output", type=Path, required=True)
    init = parser.add_mutually_exclusive_group(required=True)
    init.add_argument("--official-init", action="store_true")
    init.add_argument("--ppo50-init", action="store_true", help="Start a new run from the specified PPO 50 baseline")
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    parser.add_argument(
        "--ppo50", type=Path, default=Path("/workspace/runs/g1-stable-step-100/update-000050.pt")
    )
    parser.add_argument("--seed", type=int, default=31001)
    parser.add_argument("--num-envs", type=int, default=288)
    parser.add_argument("--job", choices=["probe", "stage", "parity", "smoke"])
    parser.add_argument("--stage", type=int, choices=[1], default=1)
    args = parser.parse_args()
    if args.num_envs < 0 or args.num_envs % 2 or (args.job and not args.num_envs):
        parser.error("Use an even number of lanes, or 0 for automatic capacity selection")
    if args.job == "parity" and args.num_envs != 4:
        parser.error("The parity probe requires exactly four lanes")
    setup()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.job:
        verify_course_config(args.output)
        worker(args)
    else:
        supervise(args)


if __name__ == "__main__":
    main()
