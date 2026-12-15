# Author: Codex (IIC)
"""Train the stable-step profile in separate training and strict evaluation scenes."""
import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HEIGHTS = (.05, .065, .10, .15, .20)
GOINGS = (.25, .26, .275, .29, .30)
KINDS = ("up", "down", "continuous")
GRACE = (20, 15, 10, 0, 0)  # accepted 2 ms ticks


def make_panel(kind, stage, width, block, *, mixed=False, gate_height=None):
    from simulation.isaaclab.stair_course import Course, geometry_batch

    if kind == "fixed":
        cases = geometry_batch(75)
        for course in cases:
            course.stable_support = True
        return cases
    cases = []
    for i in range(width):
        direction = KINDS[i % 3]
        rep = i // 3
        height = HEIGHTS[stage]
        count = 4
        going = GOINGS[(rep + block) % 5]
        if kind == "train" and mixed:
            from simulation.isaaclab.stair_mixed_run import course_params
            height, going_index, count = course_params(stage, direction, rep, block)
            going = GOINGS[going_index]
        elif kind == "train":
            if stage and (rep + block) % 10 < 3:
                height = HEIGHTS[(rep + block) % stage]
            if direction != "continuous" and (rep + block) % 4 == 0:
                count = 12
        elif kind == "promotion":
            if gate_height is not None:
                height = HEIGHTS[gate_height]
            going = GOINGS[rep % 5]
        elif kind == "long":
            direction = ("up", "down")[i % 2]
            height = HEIGHTS[(i // 10) % 5]
            going = GOINGS[(i // 2) % 5]
            count = 10
        c = Course(direction, height, steps=count, going_m=going, safe_finish=True, stable_support=True)
        c.grace_ticks = GRACE[stage]
        if mixed:
            from simulation.isaaclab.stair_mixed_run import GRACE_TICKS
            c.grace_ticks = GRACE_TICKS[stage]
        if count >= 10:
            # An externally timed forward segment long enough to traverse the entire flight.
            c.long_forward_ticks = math.ceil((c.truth["finish_x_m"] / c.speed_m_s + 2.) / .002)
            c.horizon_s = 1. + .002*c.long_forward_ticks + 4.
        cases.append(c)
    return cases


def promotion(metrics, stage, streak):
    qualified = all(m["first_step_rate"] >= .8 and m["fraction_steps"] >= .65 and m["safe_rate"] >= .4
                    for m in (metrics[k] for k in KINDS))
    streak = streak + 1 if qualified else 0
    if streak >= 2 and stage < len(HEIGHTS)-1:
        return stage + 1, 0
    return stage, streak


def checkpoint(root, index):
    return root / f"update-{index:06}.pt"


def save_update(path, actor, critic, scale, optimizer, metrics):
    import torch
    from simulation.isaaclab.stair_train import atomic_write
    record = dict(mean_policy=actor.state_dict(), critic=critic.state_dict(), log_std=scale.detach(),
                  optimizer=optimizer.state_dict(), metrics=metrics, torch_rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state())
    atomic_write(path, lambda stream: torch.save(record, stream))


def train(args, courses, env, policy, actor, reference, saved):
    import torch
    from simulation.isaaclab.stair_train import INITIAL_STD, PPOUpdateRejected, make_critic, ppo_update, replace_json
    from simulation.isaaclab.stair_ppo_optimizer import split_official_optimizer, restore_ppo_optimizer
    from simulation.isaaclab.stair_vector_collect import collect_vector_rollout
    from simulation.isaaclab.stair_verification import actor_digest
    critic = make_critic(args.device)
    if critic[0].in_features != 792:
        raise ValueError("The stable-step profile requires the 792-feature critic")
    scale = torch.nn.Parameter(torch.full((29,), math.log(INITIAL_STD), device=args.device))
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters(), scale], lr=3e-5)
    if saved is None:
        split_official_optimizer(opt, actor, critic, scale, fresh=True, warmup_updates=args.critic_warmup_updates)
    else:
        critic.load_state_dict(saved["critic"])
        with torch.no_grad():
            scale.copy_(saved["log_std"])
        restore_ppo_optimizer(opt, saved["optimizer"], actor, critic, scale)
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], args.device)
    anchor_coef = args.official_anchor_coef
    if HEIGHTS[args.stage] >= .10 and args.high_rise_anchor_coef is not None:
        anchor_coef = args.high_rise_anchor_coef
    mixed = args.fork_ppo50 is not None
    if mixed:
        from simulation.isaaclab.stair_mixed_run import anchor_decision, numerical_stop, recent, stop
        if opt.param_groups[0]["warmup_remaining"]:
            raise ValueError("The PPO 50 mixed fork requires a fully warmed parent")
        history = recent(args.output, args.start)
    for index in range(args.start + 1, args.end + 1):
        if mixed:
            anchor_coef, _, _ = anchor_decision(history)
        warm = opt.param_groups[0]["warmup_remaining"] > 0
        actor.requires_grad_(not warm)
        scale.requires_grad_(not warm)
        before = dict(actor=actor_digest(actor.state_dict()), critic=actor_digest(critic.state_dict()),
                      log_std=scale.detach().cpu().tolist())
        retries = 0
        while True:
            try:
                batch, reports, meta = collect_vector_rollout(env, courses, None, critic, scale, actor, policy,
                                                              training_identity=(args.seed, index))
                stats = ppo_update(actor, critic, scale, opt, batch, official_reference=reference,
                                   anchor_coef=anchor_coef)
                break
            except PPOUpdateRejected as exc:
                if retries >= 2:
                    if mixed:
                        stop(args.output, index, index-1, "consecutive_kl_rollbacks", detail=str(exc))
                        return
                    raise
                retries += 1
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                message = str(exc).lower()
                if mixed and any(word in message for word in ("nonfinite", "non-finite", "nan", "infinite")):
                    stop(args.output, index, index-1, "nonfinite_ppo_update", detail=str(exc))
                    return
                raise
        stats["discarded_rollouts"] = retries
        after = dict(actor=actor_digest(actor.state_dict()), critic=actor_digest(critic.state_dict()),
                     log_std=scale.detach().cpu().tolist())
        if warm and (before["actor"] != after["actor"] or before["log_std"] != after["log_std"]):
            raise RuntimeError("Critic-only update changed the behavior policy")
        if before["critic"] == after["critic"]:
            raise RuntimeError("Critic did not update")
        rows = []
        sums = Counter()
        for report, course in zip(reports, courses, strict=True):
            sums.update(report["reward_terms"])
            rows.append(dict(course=course.kind, rise=course.rise_m, going=course.going_m, steps=course.steps,
                             accepted_ticks=report["accepted_ticks"], outcome=report["outcome"],
                             max_step_reached=report["support"]["max_step_reached"], reward_terms=report["reward_terms"],
                             first_strict_witness=report["support"].get("strict_first_contact_violation"),
                             deferred_ticks=report["support"].get("response_deferred_ticks", 0)))
        total = float(batch["reward"].double().sum())
        if mixed and (not math.isfinite(total) or not all(math.isfinite(value) for value in sums.values())):
            stop(args.output, index, index-1, "nonfinite_rollout_reward")
            return
        if not math.isclose(total, sum(sums.values()), abs_tol=1e-4):
            raise ValueError("Policy batch and physical reward ledger differ")
        with torch.no_grad():
            target = batch["returns"]
            residual = target - critic(batch["critic_input"]).flatten()
            explained = float(1-residual.var()/target.var()) if target.var() > 0 else None
        metrics = dict(update=index, stage=args.stage, transitions=len(batch["reward"]), critic_width=meta["critic_feature_width"],
                       grace_ms=2*courses[0].grace_ticks, reward_terms=dict(sums), rollout_return=total,
                       value_explained_variance=explained, before=before, after=after, lanes=rows, **stats)
        if after["actor"] == before["actor"] and not warm:
            raise RuntimeError("Accepted actor update did not change the actor or encoder")
        if mixed:
            reason = numerical_stop(metrics, history)
            if reason:
                stop(args.output, index, index-1, reason, observed_ev=str(explained),
                     prior_ev=[r["value_explained_variance"] for r in history[-12:]])
                return
            history = (history + [metrics])[-26:]
            next_coef, rolling, stop_anchor = anchor_decision(history)
            metrics.update(anchor_ratio_median_10=rolling, next_anchor_coef=next_coef)
        save_update(checkpoint(args.output, index), actor, critic, scale, opt, metrics)
        replace_json(args.output/f"update-{index:06}.json", metrics)
        if mixed and stop_anchor:
            stop(args.output, index, index, "persistent_anchor_ratio_after_decay",
                 coefficient=anchor_coef, median_10=rolling)
            return


def evaluate(args, courses, env, policy, actor):
    import numpy as np
    from simulation.isaaclab.stair_course import strict_course_report_valid
    from simulation.isaaclab.stair_train import atomic_write, replace_json
    from simulation.isaaclab.stair_vector_collect import evaluate_vector_rollout
    from simulation.isaaclab.stair_verification import file_digest

    deltas = None
    if args.job == "promotion":
        offsets = (-.08, -.04, 0., .04, .08)
        deltas = [dict(x_m=offsets[i // 15], y_m=0., yaw_rad=0.) for i in range(len(courses))]
    env.measure_route_errors = True
    sha = file_digest(checkpoint(args.output, args.start))
    samples = {name: [] for name in ("slot", "episode_tick", "body_history", "depth_history", "raw_action")}

    def capture_inputs(action):
        # Preserve the actual policy call at reset and every simulated second.
        # The first pair also permits a lane-by-lane depth initialization check.
        select = np.flatnonzero(action["episode_tick"] % 500 == 0)
        if select.size:
            for key, batches in samples.items():
                value = action[key][select]
                batches.append(value.copy() if isinstance(value, np.ndarray) else value.detach().cpu().numpy())

    fixed = args.job == "fixed"
    edge = None
    if fixed and getattr(args, "fork_ppo50", None):
        from simulation.isaaclab.stair_first_edge import FixedFirstEdge
        from simulation.isaaclab.stair_sole_geometry import read_sole_shapes
        edge = FixedFirstEdge(courses, read_sole_shapes(env.stage, env.robot_prim_path))
        env.observe_first_edge = edge.observe
    reports, _ = evaluate_vector_rollout(env, courses, actor, policy, reset_deltas=deltas,
                                         on_action=capture_inputs if fixed else None)
    if fixed:
        sample_path = args.output / f"fixed-inputs-{args.start:06}.npz"
        arrays = {name: np.concatenate(batches) for name, batches in samples.items()}
        if set(arrays["slot"][arrays["episode_tick"] == 0]) != set(range(len(courses))):
            raise ValueError("Missing initial policy input on the fixed panel")
        atomic_write(sample_path, lambda f: np.savez_compressed(f, **arrays, checkpoint_sha256=sha))
    errors = env.route_error_sums
    rows = []
    for i, (c, r) in enumerate(zip(courses, reports, strict=True)):
        s = r["support"]
        proof = s["forbidden_contact"] or {}
        lip = (c.kind == "down" and proof.get("surface") == c.approach_name and
               abs(proof["point_w"][0] - c.truth["start_x_m"]) <= .02)
        rows.append(dict(course=c.kind, rise=c.rise_m, going=c.going_m, steps=c.steps, outcome=r["outcome"],
                         reached=s["max_step_reached"],
                         legacy_levels=s["ascent_levels"]+s["descent_levels"], scheduled=len(c.up_treads+c.down_treads),
                         safe=strict_course_report_valid(s), first_tread=proof.get("surface")=="iic_tread_1",
                         departure_lip=lip, lateral_mae_m=errors[i,0]/r["accepted_ticks"], yaw_mae_deg=errors[i,1]/r["accepted_ticks"]))
        if edge is not None and i in edge.lanes:
            rows[-1]["first_edge"] = edge.lanes[i].report(r["outcome"], proof)
    metrics = {}
    for name in sorted({r["course"] for r in rows}):
        group = [r for r in rows if r["course"]==name]
        metrics[name] = dict(trials=len(group), first_step_rate=np.mean([r["reached"]>0 for r in group]),
                             fraction_steps=sum(r["reached"] for r in group)/sum(r["scheduled"] for r in group),
                             safe_rate=np.mean([r["safe"] for r in group]), mean_steps=np.mean([r["reached"] for r in group]),
                             mean_steps_40ms=np.mean([r["legacy_levels"] for r in group]),
                             mean_steps_150ms=np.mean([r["reached"] for r in group]),
                             first_collision_rate=np.mean([r["first_tread"] or r["departure_lip"] for r in group]),
                             lateral_mae_m=np.mean([r["lateral_mae_m"] for r in group]),
                             yaw_mae_deg=np.mean([r["yaw_mae_deg"] for r in group]))
    prefix = args.job if args.gate_height is None else f"promotion-h{round(1000*HEIGHTS[args.gate_height]):03}"
    replace_json(args.output/f"{prefix}-{args.start:06}.json",
                 dict(update=args.start, stage=args.stage, checkpoint_sha256=sha,
                      **({"policy_inputs_sha256": file_digest(sample_path)} if fixed else {}),
                      reset_deltas=deltas, by_course=metrics, lanes=rows))


def worker(args):
    import torch
    from isaaclab.app import AppLauncher
    from simulation.isaaclab.stair_train import check_runtime
    check_runtime()
    app = AppLauncher(headless=True, enable_cameras=True, device=args.device).app
    try:
        from omni.usd import get_context
        from simulation.isaaclab.stair_vector_env import StairVectorEnv
        from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
        from simulation.isaaclab.stair_policy import StairInputs
        from simulation.isaaclab.stair_smoke import USD
        from simulation.policy.training_prep.stair_network import StairMeanPolicy
        torch.manual_seed(args.seed)
        torch.set_num_threads(1)
        count = {"train":args.num_envs, "promotion":75, "long":50, "fixed":75}[args.job]
        courses = make_panel(args.job, args.stage, count, args.start//25, mixed=args.fork_ppo50 is not None, gate_height=args.gate_height)
        actor = StairMeanPolicy(args.model).to(args.device)
        ref = deepcopy(actor).eval().requires_grad_(False)
        saved = None
        if args.start:
            saved = torch.load(checkpoint(args.output,args.start), map_location="cpu", weights_only=True)
            actor.load_state_dict(saved["mean_policy"])
        policy = VectorStairInputs(args.model, count, args.device)
        config = StairInputs(args.model, args.device, net=actor).cfg
        env = StairVectorEnv(courses, config, USD, args.device,
                             camera_factory=lambda cfg,n,dev: VectorStairDepth(n,cfg,dev))
        env.joints.verify_axes(env.robot, env.sim, get_context().get_stage(), env.robot_prim_path)
        if args.job == "train":
            train(args, courses, env, policy, actor, ref, saved)
        else:
            evaluate(args, courses, env, policy, actor)
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stable-step", required=True, action="store_true")
    p.add_argument("--official-init", required=True, action="store_true")
    p.add_argument("--updates", default=100, type=int)
    p.add_argument("--num-envs", default=75, type=int)
    p.add_argument("--critic-warmup-updates", default=20, type=int)
    p.add_argument("--official-anchor-coef", default=.02, type=float)
    p.add_argument("--high-rise-anchor-coef", type=float,
                   help="Optional reduced anchor coefficient from the 10 cm stage")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    p.add_argument("--seed", default=31001, type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fork-ppo50", type=Path, help="Parent stable run for the mixed-height continual profile")
    p.add_argument("--gate-height", type=int, choices=range(5), help=argparse.SUPPRESS)
    p.add_argument("--device", default="cuda:0", choices=["cuda:0"])
    p.add_argument("--headless", action="store_true", required=True)
    p.add_argument("--enable_cameras", action="store_true", required=True)
    p.add_argument("--job", choices=("train","promotion","fixed","long"), help=argparse.SUPPRESS)
    for key in ("stage","start","end"):
        p.add_argument("--"+key, type=int, default=0, help=argparse.SUPPRESS)
    args = p.parse_args()
    if (not Path("/.dockerenv").exists() or args.num_envs < 12 or args.critic_warmup_updates < 0 or args.updates < 1
            or not (args.official_anchor_coef == 0 or .005 <= args.official_anchor_coef <= .02)):
        p.error("Expected Docker, at least 12 lanes, positive updates, nonnegative warm-up and anchor 0 or .005–.02")
    if args.high_rise_anchor_coef is not None and not .005 <= args.high_rise_anchor_coef <= args.official_anchor_coef:
        p.error("The high-rise coefficient must be between .005 and the initial coefficient")
    if args.fork_ppo50 and (args.num_envs != 75 or args.official_anchor_coef != .005 or args.critic_warmup_updates
                             or args.high_rise_anchor_coef is not None or args.updates <= 50):
        p.error("Mixed PPO 50 requires 75 lanes, zero warm-up, anchor .005 and a target above 50")
    if args.job:
        worker(args)
        return
    from simulation.isaaclab.stair_train import replace_json
    from simulation.policy.prepare import FILES, verify
    config = dict(profile="stable-step-v1", seed=args.seed, num_envs=args.num_envs, critic_warmup=args.critic_warmup_updates,
                  official_anchor_coef=args.official_anchor_coef, official_files=FILES, promotion_every=25,
                  eval_every=50, dwell_ms=150, speed_mean_ms=20, max_path_mm=5)
    if args.high_rise_anchor_coef is not None:
        config["high_rise_anchor_coef"] = args.high_rise_anchor_coef
    for name, digest in FILES.items():
        verify((args.model/name).read_bytes(),digest)
    args.output.mkdir(parents=True,exist_ok=args.resume)
    env = {k:v for k,v in os.environ.items() if not k.startswith("G1_STAIR_")}
    env.update(G1_STAIR_CRITIC_CONTEXT="contact-terrain-v1", G1_STAIR_MATERIAL_PHASE="1", G1_STAIR_SAFE_FINISH="1",
               G1_STAIR_SLIP_ESTIMATOR="material-displacement-v2", G1_STAIR_COMMAND_PROTOCOL="operator-clock-v1")
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH", "")])
    def launch(kind, stage, start, end, extra=()):
        subprocess.run([sys.executable,"-u","-m","simulation.isaaclab.stair_stable_train",
                        *sys.argv[1:], "--job",kind,"--stage",str(stage),"--start",str(start),"--end",str(end), *extra],
                       env=env,check=True)
    with (args.output/".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.fork_ppo50:
            from simulation.isaaclab.stair_mixed_run import run
            run(args, config, launch)
            return
        path = args.output/"manifest.json"
        if args.resume:
            if json.loads(path.read_text()) != config:
                p.error("Checkpoint configuration differs from this run")
        else:
            replace_json(path,config)
        stage = streak = 0
        paths = sorted(args.output.glob("update-*.pt"))
        index = int(paths[-1].stem.split("-")[1]) if paths else 0
        if index > args.updates:
            p.error("The requested total is older than the last durable update")
        if index and not checkpoint(args.output, index).with_suffix(".json").exists():
            import torch
            saved = torch.load(checkpoint(args.output, index), weights_only=True, map_location="cpu")
            replace_json(checkpoint(args.output, index).with_suffix(".json"), saved["metrics"])

        def check_boundary(boundary, stage, streak):
            from simulation.isaaclab.stair_verification import file_digest
            digest = file_digest(checkpoint(args.output, boundary))
            panels = ["promotion", "fixed", "long"] if boundary % 50 == 0 else ["promotion"]
            for panel in panels:
                receipt = args.output / f"{panel}-{boundary:06}.json"
                if not receipt.exists():
                    launch(panel, stage, boundary, boundary)
                result = json.loads(receipt.read_text())
                if (result["checkpoint_sha256"] != digest or result["stage"] != stage
                        or result["update"] != boundary):
                    raise ValueError(f"Evaluation does not belong to update {boundary} at stage {stage}")
                if panel == "promotion":
                    scores = result["by_course"]
            return promotion(scores, stage, streak)

        for boundary in range(25, index + 1, 25):
            stage, streak = check_boundary(boundary, stage, streak)
        while index < args.updates:
            end = min(args.updates, (index // 25 + 1) * 25)
            launch("train", stage, index, end)
            index = end
            if index % 25 == 0:
                stage, streak = check_boundary(index, stage, streak)


if __name__ == "__main__":
    main()
