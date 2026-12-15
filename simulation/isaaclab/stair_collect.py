# Author: Codex (IIC)
"""Collect on-policy Isaac stair transitions with per-course GAE boundaries."""
from collections import defaultdict
import math

import torch

from simulation.isaaclab.stair_policy import PHYSICS_HZ, POLICY_HZ, POLICY_TICKS
from simulation.isaaclab.stair_smoke import json_value
from simulation.isaaclab.stair_signal_config import ppo_discount
from simulation.policy.training_prep.ppo_rollout import stair_gae


CRITIC_INPUT_DIM = 776
COURSE_ORDER = ("up", "down", "continuous")


def _critic_observation(observation, course, state, lane, tick, critic=None, tracker=None):
    """Privileged task context for the critic; the actor only gets body and depth."""
    xyz = state["torso_pose"][:3]
    relative_xyz = xyz - xyz.new_tensor((0.0, lane, course.spawn_floor_z))
    scaled_xyz = relative_xyz / xyz.new_tensor((course.truth["finish_x_m"], course.half_width, 1.0))
    time_left = max(0.0, 1.0 - tick / (PHYSICS_HZ * course.horizon_s))
    course_features = xyz.new_tensor(
        (time_left, *(float(course.kind == kind) for kind in COURSE_ORDER), course.rise_m / 0.15)
    )
    features = torch.cat((observation["body_history"][0], course_features, scaled_xyz))
    from simulation.isaaclab.stair_critic_context import StairCritic, LEGACY_WIDTH
    if not isinstance(critic, StairCritic) or critic[0].in_features == LEGACY_WIDTH:
        return features
    from simulation.isaaclab.stair_critic_context import append_context
    return append_context(features[None], critic, state["torso_pose"][None], state["torso_vel"][None],
                          state["foot_pose"][None], [course], [tracker])[0]


def _value(critic, observation):
    result = critic(observation.unsqueeze(0))
    if result.numel() != 1 or not torch.isfinite(result).all():
        raise RuntimeError("Critic must return one finite value for this accepted observation")
    return result.reshape(())


def _collect_slot(env, index, course, policy_steps, critic, log_std):
    state = env.reset(course, index)
    from simulation.isaaclab.stair_contact_curriculum import ContactResponse, apply_training_response_cost, install_training_contact, training_contact_mode
    install_training_contact(env.tracker, training_contact_mode(), policy_steps * POLICY_TICKS)
    initial_exposure = env.expose(state)
    if initial_exposure is None or initial_exposure["frame_id"] != 0:
        raise RuntimeError("Reset must supply an actual tick-zero depth exposure")
    rows = defaultdict(list)
    reward_terms = defaultdict(float)
    action_reports = []
    terminal_cause = None
    rejected_candidate = None
    for _ in range(policy_steps):
        start_tick = env.tick
        observation = env.observe(state)
        critic_observation = _critic_observation(observation, course, state, env.lane, start_tick, critic, env.tracker)
        value = _value(critic, critic_observation)
        action = env.act(state, log_std, observation=observation)
        if isinstance(env.tracker.training_contact, ContactResponse):
            env.tracker.training_contact.issued(start_tick, current_tick=env.tick)
        terms = defaultdict(float)
        for _ in range(POLICY_TICKS):
            step = env.integrate(state, action)
            apply_training_response_cost(env.tracker, step["reward_terms"], step["outcome"])
            for name, amount in step["reward_terms"].items():
                if not math.isfinite(amount):
                    raise RuntimeError(f"Nonfinite reward term {name!r}")
                terms[name] += amount
                reward_terms[name] += amount
            if step["accepted"]:
                state = step["candidate"]
                env.expose(state)
            else:
                rejected_candidate = step
                if step["outcome"] is None:
                    raise RuntimeError("A rejected physics candidate must terminate the task")
            if step["outcome"] is not None:
                terminal_cause = step["outcome"]
                break
        for key in ("body_history", "depth_history", "actor_input"):
            rows[key].append(action[key][0].clone())
        for key in ("raw_action", "mapped_target", "position_target", "applied_target", "command"):
            rows[key].append(action[key].clone())
        rows["critic_input"].append(critic_observation)
        rows["old_log_prob"].append(action["raw_action_log_prob"].clone())
        rows["value"].append(value)
        reward = sum(terms.values())
        action_reports.append(dict(start_tick=start_tick, accepted_tick=env.tick,
                                   reward=reward, reward_terms=dict(terms), terminal_cause=terminal_cause))
        if terminal_cause is not None:
            break

    final_bootstrap = torch.zeros_like(rows["value"][-1])
    if terminal_cause is None:
        if env.tick >= round(course.horizon_s * PHYSICS_HZ):
            raise RuntimeError("The finite course horizon reached without task termination")
        # No action or PD target is sampled at this live successor.
        successor = env.observe(state)
        final_bootstrap = _value(critic, _critic_observation(successor, course, state, env.lane, env.tick, critic, env.tracker))

    slot = {key: torch.stack(values) for key, values in rows.items()}
    count = len(action_reports)
    value = slot["value"]
    next_value = torch.cat((value[1:], final_bootstrap[None]))
    reward = value.new_tensor([row["reward"] for row in action_reports])
    terminal = torch.zeros(count, device=value.device, dtype=torch.bool)
    terminal[-1] = terminal_cause is not None
    batch_cut = torch.zeros_like(terminal)
    batch_cut[-1] = terminal_cause is None
    # Compute GAE per reset while still using V(s') at a live collector cut.
    advantage, returns = stair_gae(
        reward[:, None], value[:, None], next_value[:, None], terminal[:, None],
        torch.ones_like(terminal[:, None]), gamma=ppo_discount(), gae_lambda=0.95,
    )
    slot.update(reward=reward, next_value=next_value, terminal=terminal, batch_cut=batch_cut,
                advantage=advantage[:, 0], returns=returns[:, 0],
                slot=torch.full((count,), index, device=value.device, dtype=torch.long),
                accepted_tick=torch.tensor([row["accepted_tick"] for row in action_reports], device=value.device))
    report = dict(
        slot=index, course=course.kind, rise_m=course.rise_m, going_m=course.going_m, policy_steps=count, accepted_ticks=env.tick,
        candidate_ticks=env.tick + int(rejected_candidate is not None), terminal_cause=terminal_cause,
        outcome=terminal_cause or "collector_cut",
        batch_cut=terminal_cause is None, bootstrap_value=float(final_bootstrap),
        forward_command_steps=int((slot["command"][:, 0] > 0.0).sum()), reward=sum(reward_terms.values()),
        reward_terms=dict(reward_terms), actions=action_reports, support=env.tracker.report(),
        last_accepted_state=state, rejected_candidate=rejected_candidate,
    )
    return slot, json_value(report)


@torch.inference_mode(False)
@torch.no_grad()
def collect_rollout(env, courses, policy_steps, critic, log_std, *, on_slot=None):
    """Return a flat batch. Any invalid reset or slot aborts the update as a whole."""
    if not courses or (policy_steps is not None and policy_steps < 1):
        raise ValueError("Require course slots and a positive optional collector policy-step cap")
    log_std = log_std.detach().clone()
    if log_std.shape != (29,) or not torch.isfinite(log_std).all():
        raise ValueError("Require one finite log standard deviation per raw action dimension")
    slots, reports = [], []
    for index, course in enumerate(courses):
        horizon = round(course.horizon_s * POLICY_HZ)
        limit = horizon if policy_steps is None else min(policy_steps, horizon)
        try:
            slot, report = _collect_slot(env, index, course, limit, critic, log_std)
        except Exception as exc:
            raise RuntimeError(f"Rollout invalid at slot {index} ({course.kind}, {course.rise_m:g} m)") from exc
        if on_slot is not None:
            on_slot(report)
        slots.append(slot)
        reports.append(report)
    return {name: torch.cat([slot[name] for slot in slots]) for name in slots[0]}, reports
