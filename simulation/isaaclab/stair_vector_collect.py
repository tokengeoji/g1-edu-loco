# Author: Codex (IIC)
"""Collect guarded on-policy trajectories from concurrently stepped Isaac courses."""
from collections import defaultdict
from contextlib import nullcontext
import math

import numpy as np
import torch

from simulation.isaaclab.stair_command import ASCENT_SWEEP_EVAL, OPERATOR_ONLY_EVAL, OBSERVED_SWING_EVAL, PLANTED_RESTART_EVAL
from simulation.isaaclab.stair_collect import COURSE_ORDER
from simulation.isaaclab.stair_course import common_gait_rule
from simulation.isaaclab.stair_dynamics import configured_reset_profile, training_armature_profile
from simulation.isaaclab.stair_heading_reward import HEADING_REWARD_SPEC, HEADING_TERMS, StairHeadingReward
from simulation.isaaclab.stair_policy import PHYSICS_HZ, POLICY_HZ, POLICY_TICKS
from simulation.isaaclab.stair_smoke import json_value
from simulation.isaaclab.stair_signal_config import ppo_discount
from simulation.policy.training_prep.ppo_rollout import raw_action_distribution, stair_gae


def critic_input(body, env, courses, critic=None):
    """Reuse the serial critic's body channels and privileged task context."""
    pose = env.state["torso_pose"][:, :3]
    origin = pose.new_tensor([(0., lane, course.spawn_floor_z) for lane, course in zip(env.lanes, courses)])
    scale = pose.new_tensor([(course.truth["finish_x_m"], course.half_width, 1.) for course in courses])
    static = [tuple(float(course.kind == kind) for kind in COURSE_ORDER) for course in courses]
    task = pose.new_tensor([
        (max(0., 1. - tick / (PHYSICS_HZ * course.horizon_s)), *flags, course.rise_m / .15)
        for course, tick, flags in zip(courses, env.accepted_ticks, static)
    ])
    features = torch.cat((body, task, (pose - origin) / scale), dim=1)
    from simulation.isaaclab.stair_critic_context import StairCritic, LEGACY_WIDTH
    if not isinstance(critic, StairCritic) or critic[0].in_features == LEGACY_WIDTH:
        return features
    from simulation.isaaclab.stair_critic_context import append_context
    return append_context(features, critic, env.state["torso_pose"], env.state["torso_vel"],
                          env.state["foot_pose"], courses, env.trackers)


def _capture_policy_depth(world, policy, viewer, measured_depth, trace=None):
    if not world.active.any() or not policy.exposure_due(world.tick):
        return False
    if viewer is not None:
        slot = int(np.flatnonzero(world.active)[0])
        viewer.update_status(active_envs=int(world.active.sum()), shown_slot=slot,
                             simulation_time_s=world.tick / PHYSICS_HZ)
        viewer_pose = world.state["torso_pose"][slot].clone()
        if getattr(world, "elevated", False):
            viewer_pose[2] += world.lane_z_t[slot]
        viewer.prepare(viewer_pose)
    axial, camera_meta = world.camera.read(world.sim, world.state["torso_pose"])
    policy.capture(axial, world.tick)
    source = getattr(world, "command_source", None)
    if source is not None:
        source.capture(world.tick, axial, world.state, world.active)
    if trace is not None:
        trace.depth(world, policy, camera_meta, axial)
    if len(measured_depth) < 3:
        valid_px = torch.isfinite(axial).flatten(1).sum(dim=1).tolist()
        if any(px == 0 for px, is_active in zip(valid_px, world.active) if is_active):
            raise RuntimeError("An active camera returned no stereo depth during reset validation")
        measured_depth.append(dict(tick=world.tick, valid_pixels=valid_px))
    if viewer is not None:
        viewer.capture()
    return True


def _command_horizon(courses, spec):
    from simulation.isaaclab.stair_random_command import WAYPOINT_MODES, WAYPOINT_HORIZONS_S

    for course in courses:
        if spec is not None and spec.get("mode") in (*WAYPOINT_MODES, OPERATOR_ONLY_EVAL):
            if course.pre_waypoint_horizon_s is None:
                course.pre_waypoint_horizon_s = course.horizon_s
            course.horizon_s = WAYPOINT_HORIZONS_S[course.kind]
        elif getattr(course, "pre_waypoint_horizon_s", None) is not None:
            course.horizon_s = course.pre_waypoint_horizon_s
            course.pre_waypoint_horizon_s = None
    return max(round(course.horizon_s * POLICY_HZ) for course in courses)


def _configure_commands(env, spec):
    if spec is not None:
        from simulation.isaaclab.stair_random_command import EpisodeCommands
        env.command_source = EpisodeCommands(len(env.courses), env.cfg["scene"]["camera"], spec)


def _reset_inputs(policy, stage, spec, trace):
    spec = spec or {}
    seed = spec.get("seed", getattr(trace, "seed", 0))
    if hasattr(policy, "configure_trial"):
        policy.configure_trial(stage, seed, spec.get("rollout", getattr(trace, "run_id", 0)))
    policy.reset()


def _episode_metadata(env):
    reset = getattr(env, "reset_metadata", {})
    result = {"reset_profile": reset["profile"], "dynamics": reset["dynamics"]} if "dynamics" in reset else {}
    if "dense_training_profile" in reset:
        result["dense_training_profile"] = reset["dense_training_profile"]
    if "domain_randomization" in reset:
        result["domain_randomization"] = reset["domain_randomization"]
    if "reset_roundoff_correction" in reset:
        result["reset_roundoff_correction"] = reset["reset_roundoff_correction"]
    if getattr(env, "command_source", None) is not None:
        result["command_experiment"] = env.command_source.metadata()
    return result


def _qualified_support_levels(env):
    return torch.as_tensor([
        sum(flight.levels for flight in (tracker.up, tracker.down) if flight is not None)
        for tracker in env.trackers
    ], dtype=torch.long, device=env.device)


@torch.inference_mode(False)
@torch.no_grad()
def collect_vector_rollout(env, courses, policy_steps, critic, log_std, net, policy,
                           *, viewer=None, on_slot=None, trace=None, reset_deltas=None, command_experiment=None,
                           heading_penalty=False, domain_identity=None, training_identity=None):
    """Hold policy weights fixed while a group runs one episode per lane."""
    with trace if trace is not None else nullcontext():
        return _collect_vector(env, courses, policy_steps, critic, log_std, net, policy, viewer, on_slot, trace,
                               reset_deltas, command_experiment, heading_penalty, domain_identity, training_identity)


def _advance(env, raw, capture, trace):
    if trace is None:
        return env.advance(raw, after_substep=capture)
    return env.advance(raw, after_substep=capture, trace=trace)


def _collect_vector(env, courses, policy_steps, critic, log_std, net, policy, viewer, on_slot, trace,
                    reset_deltas, command_experiment, heading_penalty, domain_identity, training_identity):
    horizon = _command_horizon(courses, command_experiment)
    limit = horizon if policy_steps is None else min(horizon, policy_steps)
    count = len(courses)
    log_std = log_std.detach().clone()
    reset_options = {"training_domain": domain_identity} if domain_identity is not None else {}
    if training_identity is not None and training_armature_profile() != "off":
        reset_options["training_armature"] = True
    env.reset(reset_deltas=reset_deltas, **reset_options)
    _configure_commands(env, command_experiment)
    env.camera.reset()
    from simulation.isaaclab.stair_contact_curriculum import ContactResponse, install_training_contact, training_contact_mode
    contact_mode = training_contact_mode() if training_identity is not None else "strict"
    stable_training = training_identity is not None and getattr(courses[0], "stable_support", False)
    if stable_training:
        from simulation.isaaclab.stair_stable_reward import StableContactResponse
        grace = courses[0].grace_ticks
        contact_mode = f"stable-support-{2*grace}ms" if grace else "strict"
        for slot, tracker in enumerate(env.trackers):
            if grace:
                guard = StableContactResponse(min(limit * POLICY_TICKS, round(tracker.course.horizon_s/.002)), grace)
                tracker.training_contact = guard
                env.response_guards.append((slot, guard))
    elif contact_mode != "strict":
        for slot, tracker in enumerate(env.trackers):
            install_training_contact(tracker, contact_mode, limit * POLICY_TICKS)
            if isinstance(tracker.training_contact, ContactResponse):
                env.response_guards.append((slot, tracker.training_contact))
    from simulation.isaaclab.stair_dense_signals import CLEARANCE, PLACEMENT, DenseSignal, dense_profile, edge_table, sole_spheres
    mode = dense_profile() if training_identity is not None else "off"
    if mode != "off":
        terms = mode.split(",")
        edges = spheres = placement = None
        if CLEARANCE in terms or PLACEMENT in terms:
            from simulation.isaaclab.stair_sole_geometry import read_sole_shapes
            shapes = read_sole_shapes(env.stage, env.robot_prim_path)
            if CLEARANCE in terms:
                edges, spheres = edge_table(courses), sole_spheres(shapes)
            if PLACEMENT in terms:
                from simulation.isaaclab.stair_first_landing import FirstTreadPlacement
                placement = FirstTreadPlacement(courses, shapes)
        env.dense_signal = DenseSignal(mode, edges, spheres, placement)
        env.reset_metadata["dense_training_profile"] = mode
    if training_identity is not None:
        seed, rollout = training_identity
        _reset_inputs(policy, "train", {"seed": seed, "rollout": rollout}, trace)
    else:
        _reset_inputs(policy, "eval", command_experiment, trace)
    heading = StairHeadingReward(env.state["torso_pose"].cpu().numpy(), env.lanes, heading_penalty) if heading_penalty else None
    if trace is not None:
        trace.start(env, net, log_std, **({"heading_penalty": heading_penalty} if heading_penalty else {}))
    first_riser_x = env.state["torso_pose"].new_tensor([course.truth["start_x_m"] for course in courses])
    rows = defaultdict(list)
    histories = [[] for _ in courses]
    reward_totals = [defaultdict(float) for _ in courses]
    rejected = [None] * count
    measured_depth = []

    def capture(world):
        _capture_policy_depth(world, policy, viewer, measured_depth, trace)

    torso_poses = []

    def capture_heading(world):
        # The env replaces its accepted state tensor at each 2 ms substep.
        torso_poses.append(world.state["torso_pose"])
        capture(world)

    capture(env)
    for _ in range(limit):
        active_before = env.active.copy()
        start_tick = env.tick
        valid = torch.as_tensor(active_before, device=env.device)
        before_first_riser = (env.state["torso_pose"][:, 0] < first_riser_x).clone()
        start_accepted = env.accepted_ticks.copy()
        episode_tick = torch.as_tensor(start_accepted, device=env.device)
        support_levels = _qualified_support_levels(env)
        signals = env.observe()
        body, depth = policy.observe(start_tick, **signals)
        features = critic_input(body, env, courses, critic)
        decision_mean = net(body[valid], depth[valid])
        distribution = raw_action_distribution(decision_mean, log_std)
        sampled = distribution.sample()
        raw = body.new_zeros((count, 29))
        raw[valid] = sampled
        log_prob = body.new_zeros(count)
        log_prob[valid] = distribution.log_prob(sampled)
        value = body.new_zeros(count)
        value[valid] = critic(features[valid]).reshape(-1)
        if not torch.isfinite(torch.cat((sampled.flatten(), log_prob, value))).all():
            raise RuntimeError("Nonfinite raw policy sample, likelihood, or value")
        policy.record_actions(raw)
        if trace is not None:
            mean = torch.zeros_like(raw)
            mean[valid] = decision_mean
            slots = np.flatnonzero(active_before)
            trace.prepare_action(slots, policy, body=body, depth=depth, raw=raw, mean=mean, log_prob=log_prob,
                                 start_tick=start_tick, command=signals["command"], signals=signals)
        torso_poses.clear()
        if heading_penalty:
            source = getattr(env, "command_source", None)
            requested = source.nominal if source is not None and not heading.uncapped else signals["command"].cpu().numpy()
        step = _advance(env, raw, capture_heading if heading_penalty else capture, trace)
        if heading_penalty:
            penalties = heading.action_penalties(torch.stack(torso_poses).cpu().numpy(),
                                                 env.accepted_ticks - start_accepted, requested)
            for slot in np.flatnonzero(active_before):
                step["reward_terms"][slot].update(zip(HEADING_TERMS, penalties[slot].tolist()))
            rows["heading_penalty"].append(body.new_tensor(penalties.sum(axis=1)))
        if trace is not None:
            trace.action(slots, policy, body=body, depth=depth, raw=raw, mean=mean, log_prob=log_prob,
                         start_tick=start_tick, accepted=env.accepted_ticks, command=signals["command"], step=step)
        rewards = body.new_tensor([sum(terms.values()) for terms in step["reward_terms"]])
        if not torch.isfinite(rewards).all():
            raise RuntimeError("Nonfinite reward from a physics candidate")
        for index in np.flatnonzero(active_before):
            terms = step["reward_terms"][index]
            for key, number in terms.items():
                reward_totals[index][key] += number
            if step["rejected_candidates"][index] is not None:
                rejected[index] = step["rejected_candidates"][index]
            histories[index].append(dict(
                start_tick=start_tick, accepted_tick=int(env.accepted_ticks[index]),
                reward=sum(terms.values()), reward_terms=terms,
                terminal_cause=step["terminal"][index],
            ))
        terminal = torch.as_tensor([reason is not None for reason in step["terminal"]], device=env.device)
        tensors = dict(body_history=body, depth_history=depth, critic_input=features, raw_action=raw,
                       old_log_prob=log_prob, value=value, reward=rewards, valid=valid, terminal=terminal,
                       episode_tick=episode_tick, support_levels=support_levels,
                       accepted_tick=torch.as_tensor(env.accepted_ticks.copy(), device=env.device),
                       next_support_levels=_qualified_support_levels(env),
                       before_first_riser=before_first_riser)
        tensors.update({key: step[key] for key in ("mapped_target", "position_target", "applied_target")})
        tensors["command"] = signals["command"]
        for name, tensor in tensors.items():
            rows[name].append(tensor)
        if not env.active.any():
            break

    data = {name: torch.stack(tensors) for name, tensors in rows.items()}
    rows.clear()  # Release per-decision tensors before compacting valid transitions.
    values = data["value"]
    valid = data.pop("valid")
    bootstrap = torch.zeros_like(values[-1])
    if env.active.any():
        if policy_steps is None:
            raise RuntimeError("The finite course horizon reached without task termination")
        # An optional collector cut bootstraps from a true accepted successor.
        mask = torch.as_tensor(env.active.copy(), device=env.device)
        body, _ = policy.observe(env.tick, **env.observe())
        bootstrap[mask] = critic(critic_input(body, env, courses, critic)[mask]).reshape(-1)
    data["next_value"] = torch.where(data["terminal"], 0., torch.cat((values[1:], bootstrap[None])))
    data["advantage"], data["returns"] = stair_gae(
        data["reward"], values, data["next_value"], data["terminal"], valid, gamma=ppo_discount(), gae_lambda=.95,
    )
    data["batch_cut"] = torch.zeros_like(valid)
    data["batch_cut"][-1] = torch.as_tensor(env.active.copy(), device=env.device)
    data["slot"] = torch.arange(count, device=env.device).expand_as(values)
    reports = []
    for index, course in enumerate(courses):
        cause = env.terminations[index]
        report = json_value(dict(
            slot=index, course=course.kind, rise_m=course.rise_m, going_m=course.going_m,
            lane_world_y_m=float(env.lanes[index]),
            gait_rule_id=course.gait_rule_id,
            policy_steps=len(histories[index]), accepted_ticks=int(env.accepted_ticks[index]),
            candidate_ticks=int(env.accepted_ticks[index]) + int(rejected[index] is not None),
            outcome=cause or "collector_cut", terminal_cause=cause, batch_cut=cause is None,
            forward_command_steps=int(((data["command"][:, index, 0] > 0) & valid[:, index]).sum()),
            bootstrap_value=float(bootstrap[index]), reward=sum(reward_totals[index].values()),
            reward_terms=dict(reward_totals[index]), actions=histories[index],
            support=env.trackers[index].report(), rejected_candidate=rejected[index],
            last_accepted_state={key: value[index] for key, value in env.state.items()},
        ))
        if on_slot is not None:
            on_slot(report)
        reports.append(report)
    if not math.isfinite(float(data["next_value"][valid].sum())):
        raise RuntimeError("Nonfinite bootstrap value in the collected trajectories")
    return {key: value[valid] for key, value in data.items()}, reports, dict(
        training_contact_profile=contact_mode, ppo_gamma=ppo_discount(), critic_feature_width=features.shape[1], reward_profile=getattr(env.trackers[0], "reward_profile", "legacy"),
        actor_sensors=getattr(getattr(policy, "sensor_trial", None), "spec", {"profile":"clean"}), **_episode_metadata(env), engine_ticks=env.tick, cameras_at_start=measured_depth, gait_rule_id=common_gait_rule(courses), reset_deltas=(env.reset_metadata["reset_deltas"] if command_experiment and "straight_exposure" in command_experiment else reset_deltas),
        **({"heading_penalty_enabled": True, "heading_reward": heading.spec} if heading_penalty else {}),
        partial_traces=[] if trace is None else trace.finish(reports),
        episode_archive=None if trace is None else trace.archive,
    )


@torch.inference_mode(False)
@torch.no_grad()
def evaluate_vector_rollout(env, courses, net, policy, *, viewer=None, reset_profile=None, on_action=None, trace=None, command_experiment=None, reset_deltas=None):
    """Run the exact policy mean to each lane's real task terminal.

    An optional action observer receives aligned active rows after physics. Its
    rows can include rejected or terminal actions, as described by the reports.
    """
    count = len(courses)
    if command_experiment and "straight_exposure" in command_experiment:
        raise ValueError("The sampled straight-exposure mix cannot replace a fixed evaluation protocol")
    if not count or tuple(courses) != tuple(env.courses):
        raise ValueError("Evaluation courses must match the nonempty parallel scene lanes")
    device = torch.device(env.device)
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices.append(device.index if device.index is not None else torch.cuda.current_device())
    was_training = net.training
    # Reset and renderer use the same scene path as training. Even a future
    # reset or sensor with Torch randomness can't change the next PPO sample.
    with torch.random.fork_rng(devices=cuda_devices), (trace if trace is not None else nullcontext()):
        net.eval()
        try:
            return _evaluate_courses(env, courses, net, policy, viewer, reset_profile, on_action, trace, command_experiment, reset_deltas)
        finally:
            net.train(was_training)


def _evaluate_courses(env, courses, net, policy, viewer, reset_profile, on_action, trace, command_experiment, reset_deltas=None):
    count = len(courses)
    horizon = _command_horizon(courses, command_experiment)
    reset_profile = configured_reset_profile(reset_profile)
    env.reset(reset_profile=reset_profile, **({"reset_deltas": reset_deltas} if reset_deltas is not None else {}))
    if command_experiment is not None and command_experiment.get("mode") == ASCENT_SWEEP_EVAL:
        from simulation.isaaclab.stair_entry_sweep_evaluation import FrozenSweepCommands
        env.command_source = FrozenSweepCommands(count, env.cfg["scene"]["camera"], command_experiment)
    elif command_experiment is not None and command_experiment.get("mode") == OPERATOR_ONLY_EVAL:
        from simulation.isaaclab.stair_entry_operator_only import OrdinalWaypointCommands
        env.command_source = OrdinalWaypointCommands(count, env.cfg["scene"]["camera"], command_experiment)
    elif command_experiment is not None and command_experiment.get("mode") in (PLANTED_RESTART_EVAL, OBSERVED_SWING_EVAL):
        from simulation.isaaclab.stair_entry_planted_restart import PlantedRestartReadiness
        from simulation.isaaclab.stair_random_command import EpisodeCommands, RANDOM
        camera = env.cfg["scene"]["camera"]
        env.command_source = EpisodeCommands(count, camera, {**command_experiment, "mode": RANDOM})
        env.command_source.spec = dict(command_experiment)
        if command_experiment["mode"] == PLANTED_RESTART_EVAL:
            env.command_source.gate = PlantedRestartReadiness(count, camera)
        else:
            from simulation.isaaclab.stair_entry_swing_foot import ObservedSwingFootReadiness
            env.command_source.gate = ObservedSwingFootReadiness(count, camera)
    else:
        _configure_commands(env, command_experiment)
    _reset_inputs(policy, "eval", command_experiment, trace)
    if trace is not None:
        trace.start(env, net)
    action_counts = np.zeros(count, dtype=int)
    reward_totals = np.zeros(count)
    reward_ledgers = [defaultdict(float) for _ in courses]
    guards = [None] * count
    measured_depth = []
    depth_exposures = 0

    def capture(world):
        nonlocal depth_exposures
        depth_exposures += _capture_policy_depth(world, policy, viewer, measured_depth, trace)

    capture(env)
    for _ in range(horizon):
        active_before = env.active.copy()
        indices = np.flatnonzero(active_before)
        active = torch.as_tensor(active_before, device=env.device)
        if on_action is not None:
            episode_ticks = env.accepted_ticks[indices]
            support_levels = _qualified_support_levels(env)[active]
        start_tick, signals = env.tick, env.observe()
        body, depth = policy.observe(start_tick, **signals)
        means = net(body[active], depth[active])
        if means.shape != (len(indices), 29) or not torch.isfinite(means).all():
            raise RuntimeError("Evaluation requires 29 finite policy means per active lane")
        raw = body.new_zeros((count, 29))
        raw[active] = means
        policy.record_actions(raw)
        if trace is not None:
            trace.prepare_action(indices, policy, body=body, depth=depth, raw=raw, mean=raw, log_prob=None,
                                 start_tick=start_tick, command=signals["command"], signals=signals)
        step = _advance(env, raw, capture, trace)
        if trace is not None:
            trace.action(indices, policy, body=body, depth=depth, raw=raw, mean=raw, log_prob=None,
                         start_tick=start_tick, accepted=env.accepted_ticks, command=signals["command"], step=step)
        if on_action is not None:
            on_action(dict(
                body_history=body[active], depth_history=depth[active], raw_action=means,
                slot=indices, episode_tick=episode_ticks, accepted_tick=env.accepted_ticks[indices],
                support_levels=support_levels, next_support_levels=_qualified_support_levels(env)[active],
            ))
        action_counts[indices] += 1
        for index in indices:
            reward = sum(step["reward_terms"][index].values())
            if not math.isfinite(reward):
                raise RuntimeError(f"Nonfinite evaluation reward in lane {index}")
            reward_totals[index] += reward
            for name, value in step["reward_terms"][index].items():
                reward_ledgers[index][name] += value
            rejected = step["rejected_candidates"][index]
            if rejected is not None:
                guards[index] = json_value({key: rejected[key] for key in (
                    "candidate_tick", "accepted_tick", "violations", "restoration_max_abs_error",
                )})
        if not env.active.any():
            break
    if env.active.any() or any(cause is None for cause in env.terminations):
        raise RuntimeError("The finite evaluation horizon reached without a real terminal in every lane")

    reports = []
    for index, course in enumerate(courses):
        outcome = env.terminations[index]
        support = env.trackers[index].report()
        if trace is None:
            support.pop("down_landing_events", None)
        accepted_ticks = int(env.accepted_ticks[index])
        reports.append(dict(
            slot=index, course=course.kind, rise_m=course.rise_m, going_m=course.going_m,
            lane_world_y_m=float(env.lanes[index]),
            gait_rule_id=course.gait_rule_id,
            outcome=outcome, success=outcome == "complete",
            policy_steps=int(action_counts[index]), accepted_ticks=accepted_ticks,
            accepted_s=accepted_ticks / PHYSICS_HZ, reward=float(reward_totals[index]),
            reward_terms=dict(reward_ledgers[index]), support=support, rejected_candidate=guards[index],
        ))
    return reports, dict(
        actor_sensors=getattr(getattr(policy, "sensor_trial", None), "spec", {"profile":"clean"}), **_episode_metadata(env), engine_ticks=env.tick, depth_exposures=depth_exposures, cameras_at_start=measured_depth,
        gait_rule_id=common_gait_rule(courses),
        successful_lanes=sum(lane["success"] for lane in reports),
        partial_traces=[] if trace is None else trace.finish(reports),
        episode_archive=None if trace is None else trace.archive,
    )
