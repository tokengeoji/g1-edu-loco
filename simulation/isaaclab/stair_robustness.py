# Author: Codex (IIC)
"""Evaluate immutable G1 stair policies with full traces and fixed trial assignments."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BLOCK_SIZE = 20
PILOT_SHA256 = "dc94edb5916ff5d6c52f2501427019eb899dfcdad3a32ba47a8c1c21435d353d"
PILOT_GEOMETRY = {
    "nominal": (0.85, 0.35),
    "short-approach-short-going": (0.80, 0.33),
    "short-approach-long-going": (0.80, 0.37),
    "long-approach-short-going": (0.90, 0.33),
    "long-approach-long-going": (0.90, 0.37),
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write_summary(path, value):
    temporary = path.with_suffix(".pending")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.rename(path)
    descriptor = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def pilot_blocks(directory):
    path = directory / "plan.json"
    if digest(path) != PILOT_SHA256:
        raise ValueError("Frozen pilot trial plan hash disagrees")
    plan = read(path)
    blocks = [[trial for trial in plan["trials"] if trial["block"] == block] for block in range(4)]
    if [len(block) for block in blocks] != [BLOCK_SIZE] * 4:
        raise ValueError("Expected four groups of 20 lanes")
    ids, seeds = set(), set()
    for trials in blocks:
        counts = Counter((entry["policy_mode"], entry["geometry"]) for entry in trials)
        if counts["ppo_sample", "nominal"] != 8 or counts["student_mean", "nominal"] != 2:
            raise ValueError("Unexpected number of nominal slots")
        if any(counts["ppo_sample", g] != 2 for g in PILOT_GEOMETRY if g != "nominal"):
            raise ValueError("Unbalanced held-out stochastic geometry")
        for slot, trial in enumerate(trials):
            if (trial["slot"] != slot or trial["course"] != "up" or trial["rise_mm"] != 65
                    or trial["id"] in ids or trial["seed"] in seeds
                    or (trial["approach_m"], trial["going_m"]) != PILOT_GEOMETRY[trial["geometry"]]):
                raise ValueError("Invalid preregistered pilot trial")
            ids.add(trial["id"])
            seeds.add(trial["seed"])
    return plan, blocks


def block_result(directory, plan_sha, checkpoint_sha, trials):
    block = read(directory / "result.json")
    if (block["status"] != "complete" or block["plan_sha256"] != plan_sha
            or block["checkpoint_sha256"] != checkpoint_sha or block["optimizer_updates"] != 0
            or len(block["episodes"]) != len(trials)):
        raise ValueError(f"Unsealed or mismatched evaluation block: {directory}")
    checked = {}
    for slot, (trial, ep) in enumerate(zip(trials, block["episodes"])):
        archive = (directory / ep["archive"]).resolve(strict=True)
        if not archive.is_relative_to(directory.resolve()):
            raise ValueError(f"Trial archive is outside its block: {archive}")
        if archive not in checked:
            contents = read(archive)
            if contents["status"] != "recorded" or contents["verification_trials"] != trials:
                raise ValueError(f"Unsealed or incorrect trial assignments: {archive}")
            checked[archive] = digest(archive), contents["lanes"]
        archive_sha, lanes = checked[archive]
        if (trial["id"] != ep["id"] or ep["archive_sha256"] != archive_sha or ep["slot"] != slot
                or lanes[slot]["slot"] != slot or lanes[slot]["outcome"] != ep["outcome"]):
            raise ValueError(f"Trial result or receipt digest disagrees: {trial['id']}")
    return block


def wilson(wins, total):
    z = 1.959963984540054
    p = wins / total
    d = 1 + z * z / total
    center = (p + z * z / (2 * total)) / d
    half = z / d * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total)
    return [max(0.0, center - half), min(1.0, center + half)]


def outcomes(rows, *, interval):
    wins = sum(row["outcome"] == "complete" for row in rows)
    record = dict(completions=wins, trials=len(rows), rate=wins / len(rows),
                  terminal_reasons=dict(Counter(row["outcome"] for row in rows)),
                  ascent_levels=dict(Counter(row["ascent_levels"] for row in rows)))
    if interval:
        record["wilson_95"] = wilson(wins, len(rows))
    return record


def attempt_directory(root, index, attempt):
    name = f"block-{index:02d}"
    return root / (name if attempt == 1 else f"{name}-attempt-{attempt:02d}")


def observed_block(root, index):
    completed = [attempt_directory(root, index, attempt) for attempt in (1, 2)
                 if (attempt_directory(root, index, attempt) / "result.json").is_file()]
    if len(completed) > 1:
        raise ValueError(f"Block {index} has multiple completed attempts")
    return completed[0] if completed else None


def summarize_pilot(directory):
    plan, blocks = pilot_blocks(directory)
    results = []
    for index, trials in enumerate(blocks):
        block_dir = observed_block(directory, index)
        if block_dir is None:
            raise ValueError(f"Preregistered block {index} has no recorded result")
        block = block_result(block_dir, PILOT_SHA256, plan["checkpoint_sha256"], trials)
        for ep, trial in zip(block["episodes"], trials):
            results.append(dict(ep, trial=trial, archive=str(block_dir / ep["archive"])))
    sampled = [row for row in results if row["trial"]["policy_mode"] == "ppo_sample"]
    mean = [row for row in results if row["trial"]["policy_mode"] == "student_mean"]
    is_nominal = lambda row: row["trial"]["geometry"] == "nominal"
    nominal = outcomes([row for row in sampled if is_nominal(row)], interval=True)
    heldout = outcomes([row for row in sampled if not is_nominal(row)], interval=True)
    report = dict(status="complete", finished_utc=utc(), optimizer_updates=0,
                  checkpoint_sha256=plan["checkpoint_sha256"], plan_sha256=PILOT_SHA256,
                  sampled_nominal=nominal, sampled_heldout=heldout,
                  sampled_heldout_minus_nominal_rate=heldout["rate"] - nominal["rate"],
                  student_mean_nominal=outcomes([row for row in mean if is_nominal(row)], interval=False),
                  student_mean_heldout=outcomes([row for row in mean if not is_nominal(row)], interval=False),
                  sampled_by_geometry={g: outcomes([row for row in sampled if row["trial"]["geometry"] == g],
                                                   interval=True) for g in PILOT_GEOMETRY},
                  student_mean_by_geometry={g: outcomes([row for row in mean if row["trial"]["geometry"] == g],
                                                        interval=False) for g in PILOT_GEOMETRY},
                  sampled_by_scene=[{
                      cohort: outcomes([row for row in sampled if row["trial"]["block"] == block
                                        and is_nominal(row) == (cohort == "nominal")], interval=False)
                      for cohort in ("nominal", "heldout")} for block in range(len(blocks))],
                  limitations=plan["limitations"], episodes=results)
    write_summary(directory / "summary.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "episodes"}), flush=True)


def run_block(args, directory, plan_sha, checkpoint, checkpoint_sha, trials):
    import numpy as np
    import torch
    from isaaclab.app import AppLauncher
    from simulation.isaaclab.stair_course import Course, GAIT_RULE_ID
    from simulation.isaaclab.stair_policy import DEPTH_HZ, PHYSICS_HZ, POLICY_HZ
    from simulation.isaaclab.stair_smoke import USD, write_json
    from simulation.isaaclab.stair_train import check_runtime
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    if not Path("/.dockerenv").exists() or args.device != "cuda:0" or not args.headless or not args.enable_cameras:
        raise ValueError("Use the existing container with --device cuda:0 --headless --enable_cameras")
    device = torch.device(args.device)
    directory.mkdir()
    started = utc()
    started_wall = perf_counter()
    gpu = check_runtime()
    contents = checkpoint.read_bytes()
    if sha256(contents).hexdigest() != checkpoint_sha:
        raise ValueError("Behavior checkpoint SHA-256 mismatch")
    payload = torch.load(BytesIO(contents), map_location="cpu", weights_only=True)
    net = StairMeanPolicy().to(device=device).eval().requires_grad_(False)
    net.load_state_dict(payload["mean_policy"], strict=True)
    log_std = payload["log_std"].to(device=device)
    if (log_std.shape != (29,) or not torch.isfinite(log_std.exp()).all()
            or not torch.isfinite(log_std).all() or (log_std.exp() <= 0).any()
            or any(not param.isfinite().all() for param in net.parameters())):
        raise ValueError("Nonfinite policy checkpoint")
    sources = [Path(__file__), *(Path(__file__).parent / name for name in
                ("stair_vector_trace.py", "stair_episode_archive.py", "stair_vector_env.py", "stair_vector_depth.py",
                 "stair_course.py", "stair_policy.py", "stair_contacts.py")
                if (Path(__file__).parent / name).exists())]
    app = AppLauncher(args).app
    try:
        import omni.usd
        from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
        from simulation.isaaclab.stair_vector_env import StairVectorEnv
        from simulation.isaaclab.stair_vector_trace import VectorStairTrace, _policy_sha

        courses = [Course(t["course"], t["rise_mm"] / 1000.0,
                          approach_m=t["approach_m"], going_m=t["going_m"]) for t in trials]
        inputs = VectorStairInputs(args.model, len(trials), device)
        env = StairVectorEnv(courses, inputs.cfg, USD, str(device),
                             camera_factory=lambda cfg, count, dev: VectorStairDepth(count, cfg, dev))
        axes = env.joints.verify_axes(env.robot, env.sim, omni.usd.get_context().get_stage(), env.robot_prim_path)
        mixed = any(t.get("policy_mode") == "ppo_sample" for t in trials)
        trace = VectorStairTrace(directory / "traces", run_id=f"{directory.parent.name}/{directory.name}",
                                 seed=int(trials[0]["seed"]), policy_mode="mixed_robustness" if mixed else "student_mean",
                                 retain_milestones=False)
        trace.checkpoint_sha256 = checkpoint_sha
        trace.checkpoint_path = checkpoint
        trace.verification_trials = trials
        actor_sha = _policy_sha(net, None)
        write_json(directory / "manifest.json", dict(
            started_utc=started, checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha,
            historical_ppo_updates=payload["progress"]["ppo_updates"], optimizer_updates=0,
            historical_optimizer_steps=payload["progress"]["optimizer_steps"],
            actor_sha256=actor_sha, exact_checkpoint_log_std=log_std,
            plan_sha256=plan_sha, gpu=gpu, gait_rule_id=GAIT_RULE_ID, courses=[c.metadata() for c in courses],
            source_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            source_sha256={str(p.relative_to(ROOT)): digest(p) for p in sources},
            physics_hz=PHYSICS_HZ, policy_hz=POLICY_HZ, depth_hz=DEPTH_HZ, usd=str(USD),
            torch=torch.__version__, isaac_sim=Path("/isaac-sim/VERSION").read_text().strip(),
            model=str(args.model), env_yaml_sha256=digest(args.model / "params" / "env.yaml"),
            joint_axes=axes, joint_contract=env.joints.contract(), trials=trials,
        ))
        with trace, torch.no_grad():
            reports = run_episodes(env, inputs, net, log_std if mixed else None, trials, trace, np, torch)
            trace.finish(reports)
        receipt_paths = list((directory / "traces" / "all-rollouts").glob("*/receipt.json"))
        if len(receipt_paths) != 1:
            raise RuntimeError(f"Expected exactly one full receipt and found {receipt_paths}")
        receipt = receipt_paths[0]
        receipt_digest = digest(receipt)
        if receipt_digest != receipt.parent.name:
            raise RuntimeError("Full receipt content address does not match")
        episodes = [dict(id=trial["id"], slot=slot, archive=str(receipt.relative_to(directory)),
                         archive_sha256=receipt_digest, outcome=report["outcome"],
                         ascent_levels=report["support"]["ascent_levels"],
                         descent_levels=report["support"]["descent_levels"], accepted_ticks=report["accepted_ticks"],
                         reason=report["terminal_cause"], guard=report["rejected_candidate"])
                    for slot, (trial, report) in enumerate(zip(trials, reports))]
        write_summary(directory / "result.json", dict(
            status="complete", finished_utc=utc(), elapsed_wall_s=perf_counter() - started_wall,
            optimizer_updates=0, plan_sha256=plan_sha, checkpoint_sha256=checkpoint_sha,
            actor_sha256=actor_sha, episodes=episodes,
        ))
        print(json.dumps(dict(block=directory.name, reasons=dict(Counter(ep["reason"] for ep in episodes)),
                              receipt=str(receipt))), flush=True)
    finally:
        # Capture and receipt writes have finished before Kit shuts down.
        app.close(wait_for_replicator=False, skip_cleanup=True)


def run_episodes(env, inputs, net, log_std, trials, trace, np, torch):
    from simulation.isaaclab.stair_course import GAIT_RULE_ID
    from simulation.isaaclab.stair_policy import POLICY_HZ
    from simulation.isaaclab.stair_smoke import json_value
    from simulation.policy.training_prep.ppo_rollout import raw_action_distribution

    if any("reset_delta" in t for t in trials):
        env.reset(reset_deltas=[t["reset_delta"] for t in trials])
    else:
        env.reset()
    inputs.reset()
    lane_modes = [trial.get("policy_mode", "student_mean") for trial in trials]
    baselines = env.reset_metadata.get("baseline_torso_xy_yaw") or [None] * len(trials)
    trace.lane_provenance = {slot: dict(trial, policy_mode=lane_modes[slot], baseline_torso_xy_yaw=baselines[slot])
                             for slot, trial in enumerate(trials)}
    trace.start(env, net, log_std)
    generators = {slot: torch.Generator(device=env.device).manual_seed(trials[slot]["seed"])
                  for slot, mode in enumerate(lane_modes) if mode == "ppo_sample"}
    sigma = None if log_std is None else log_std.exp()
    reward_terms = [Counter() for _ in trials]
    action_counts = np.zeros(len(trials), dtype=np.int64)
    guards = [None] * len(trials)

    def expose(world):
        if not world.active.any() or not inputs.exposure_due(world.tick):
            return
        axial, meta = world.camera.read(world.sim, world.state["torso_pose"])
        inputs.capture(axial, world.tick)
        if inputs.frame_id < 3 and (meta["valid_pixels"][world.active] <= 0).any():
            raise RuntimeError("Initial RTX stereo exposure has no valid pixels in an active lane")
        trace.depth(world, inputs, meta, axial=axial)

    expose(env)
    for _ in range(max(round(course.horizon_s * POLICY_HZ) for course in env.courses)):
        slots = np.flatnonzero(env.active)
        active = torch.as_tensor(slots, device=env.device)
        tick = env.tick
        signals = env.observe()
        body, depth = inputs.observe(tick, **signals)
        mean = torch.zeros((len(trials), 29), device=env.device, dtype=body.dtype)
        mean[active] = net(body[active], depth[active])
        raw = mean.clone()
        log_prob = None
        if log_std is not None:
            sampled = [slot for slot in slots if slot in generators]
            log_prob = torch.full((len(trials),), float("nan"), device=env.device, dtype=body.dtype)
            if sampled:
                eps = torch.stack([torch.randn((29,), dtype=body.dtype, device=env.device, generator=generators[slot])
                                   for slot in sampled])
                raw[sampled] = mean[sampled] + sigma * eps
                log_prob[sampled] = raw_action_distribution(mean[sampled], log_std).log_prob(raw[sampled])
                if not torch.isfinite(log_prob[sampled]).all():
                    raise RuntimeError("Nonfinite raw Gaussian likelihood")
        trace.prepare_action(slots, inputs, body=body, depth=depth, raw=raw, mean=mean, log_prob=log_prob,
                             start_tick=tick, command=signals["command"], signals=signals)
        inputs.record_actions(raw)
        step = env.advance(raw, after_substep=expose, trace=trace)
        trace.action(slots, inputs, body=body, depth=depth, raw=raw, mean=mean, log_prob=log_prob,
                     start_tick=tick, accepted=env.accepted_ticks, command=signals["command"], step=step)
        for slot in slots:
            action_counts[slot] += 1
            reward_terms[slot].update(step["reward_terms"][slot])
            if step["rejected_candidates"][slot] is not None:
                guards[slot] = step["rejected_candidates"][slot]
        if not env.active.any():
            break
    if env.active.any() or any(reason is None for reason in env.terminations):
        raise RuntimeError("Fixed course horizon did not yield a genuine terminal in every lane")
    return [json_value(dict(
        slot=slot, gait_rule_id=GAIT_RULE_ID, course=course.kind, rise_m=course.rise_m, going_m=course.going_m,
        policy_steps=int(action_counts[slot]), accepted_ticks=int(env.accepted_ticks[slot]),
        candidate_ticks=int(env.accepted_ticks[slot]) + int(guards[slot] is not None),
        outcome=env.terminations[slot], terminal_cause=env.terminations[slot], batch_cut=False,
        reward=sum(reward_terms[slot].values()), reward_terms=dict(reward_terms[slot]),
        support=env.trackers[slot].report(), rejected_candidate=guards[slot],
        last_accepted_state={key: value[slot] for key, value in env.state.items()},
    )) for slot, course in enumerate(env.courses)]


def main():
    from isaaclab.app import AppLauncher

    parser = ArgumentParser(description=__doc__)
    pick = parser.add_mutually_exclusive_group(required=True)
    pick.add_argument("--pilot", type=Path)
    pick.add_argument("--candidate", type=Path)
    pick.add_argument("--diagnostic-plan", type=Path)
    parser.add_argument("--plan-sha")
    parser.add_argument("--block", type=int)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    if args.candidate:
        run_candidate(args)
        return
    if args.diagnostic_plan:
        run_diagnostic(args)
        return
    plan, blocks = pilot_blocks(args.pilot)
    if args.block is None:
        summarize_pilot(args.pilot)
        return
    if not 0 <= args.block < len(blocks) or not 1 <= args.attempt <= 2:
        parser.error("Use a preregistered pilot block 0–3 and attempt 1–2")
    directory = attempt_directory(args.pilot, args.block, args.attempt)
    run_block(args, directory, PILOT_SHA256, args.pilot / plan["checkpoint_file"],
              plan["checkpoint_sha256"], blocks[args.block])


def run_diagnostic(args):
    path = args.diagnostic_plan.resolve(strict=True)
    if digest(path) != args.plan_sha:
        raise ValueError("Diagnostic assessment must name the previously committed plan digest")
    plan = read(path)
    if args.block is None or not 0 <= args.block < plan["scene_blocks"] or not 1 <= args.attempt <= 2:
        raise ValueError("Select one fixed diagnostic block and at most one repeat")
    trials = [trial for trial in plan["trials"] if trial["block"] == args.block]
    if not 0 < len(trials) <= BLOCK_SIZE or any(t["slot"] != slot for slot, t in enumerate(trials)):
        raise ValueError("Diagnostic trial list must be in consecutive physical lane order")
    if (len({t["id"] for t in plan["trials"]}) != len(plan["trials"])
            or len({t["seed"] for t in trials}) != len(trials)):
        raise ValueError("Diagnostic plan has duplicate trial identities or random streams")
    run_block(args, attempt_directory(path.parent, args.block, args.attempt), args.plan_sha,
              path.parent / plan["checkpoint_file"], plan["checkpoint_sha256"], trials)


def run_candidate(args):
    from simulation.isaaclab.stair_verification import canonical_digest, robust_plan

    candidate = args.candidate.resolve(strict=True)
    metadata = read(candidate / "candidate.json")
    checkpoint = candidate / "behavior.pt"
    checkpoint_sha = digest(checkpoint)
    plan = robust_plan()
    plan_sha = canonical_digest(plan)
    if (metadata["plan_sha256"] != plan_sha or metadata["checkpoint_sha256"] != checkpoint_sha
            or metadata["policy_mode"] != "student_mean" or metadata["gait_rule_id"] != plan["gait_rule_id"]):
        raise ValueError("Frozen behavior and preregistered verification candidate disagree")
    schedule = sorted(plan["trials"], key=lambda trial: (trial["index"], trial["seed"]))
    blocks = [schedule[start:start + BLOCK_SIZE] for start in range(0, len(schedule), BLOCK_SIZE)]
    root = candidate / "robust-blocks"
    root.mkdir(exist_ok=True)
    if args.block is not None:
        if not 0 <= args.block < len(blocks) or not 1 <= args.attempt <= 2:
            raise ValueError("Select a canonical challenge block and at most one repeat")
        run_block(args, attempt_directory(root, args.block, args.attempt), plan_sha, checkpoint,
                  checkpoint_sha, blocks[args.block])
        return
    if (candidate / "verification.json").exists():
        raise FileExistsError("This frozen candidate already has a sealed receipt")
    evaluator_sha = digest(Path(__file__))
    episodes, manifests = [], []
    for index, trials in enumerate(blocks):
        directory = observed_block(root, index)
        if directory is None:
            for attempt in (1, 2):
                directory = attempt_directory(root, index, attempt)
                log = root / f"{directory.name}.log"
                if directory.exists() or log.exists():
                    continue
                command = [sys.executable, "-u", "-m", "simulation.isaaclab.stair_robustness",
                           "--candidate", str(candidate), "--block", str(index), "--attempt", str(attempt),
                           "--model", str(args.model), "--headless", "--enable_cameras", "--device", "cuda:0"]
                with log.open("xb") as stream:
                    run = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                if run.returncode == 0:
                    break
            directory = observed_block(root, index)
        if directory is None:
            raise RuntimeError(f"Canonical block {index} could not be completed; see {root}")
        result = block_result(directory, plan_sha, checkpoint_sha, trials)
        manifest_path = directory / "manifest.json"
        manifest = read(manifest_path)
        if (result["actor_sha256"] != metadata["actor_sha256"]
                or manifest["source_sha256"]["simulation/isaaclab/stair_robustness.py"] != evaluator_sha):
            raise ValueError(f"Behavior tensors or evaluator source changed in {directory}")
        episodes.extend(dict(id=entry["id"], slot=entry["slot"], archive_sha256=entry["archive_sha256"],
                             archive=str((directory / entry["archive"]).relative_to(candidate)))
                        for entry in result["episodes"])
        manifests.append(dict(path=str(manifest_path.relative_to(candidate)), sha256=digest(manifest_path),
                              gpu=manifest["gpu"], isaac_sim=manifest["isaac_sim"], torch=manifest["torch"]))
        print(f"Sealed verification block {index + 1}/{len(blocks)} at {directory}", flush=True)
    if len(episodes) != len(plan["trials"]):
        raise RuntimeError("Did not observe every preregistered verification trial")
    write_summary(candidate / "verification.json", dict(
        schema=1, plan_sha256=plan_sha, checkpoint_sha256=checkpoint_sha,
        actor_sha256=metadata["actor_sha256"], policy_mode="student_mean", episodes=episodes,
        provenance=dict(evaluator_sha256=evaluator_sha, optimizer_updates=0,
                        sealed_utc=utc(), block_manifests=manifests),
    ))


if __name__ == "__main__":
    main()

