# Author: Codex
"""Fixed-length, continuously auto-reset sequential PPO rollouts."""
import torch

from simulation.isaaclab.stair_collect import COURSE_ORDER
from simulation.isaaclab.stair_critic_context import HEADING_WIDTH, LEGACY_WIDTH, StairCritic, append_context
from simulation.isaaclab.stair_policy import PHYSICS_HZ, POLICY_TICKS
from simulation.isaaclab.stair_sequential_metrics import DIAGNOSTICS, PROGRESS, rollout_metrics
from simulation.isaaclab.stair_signal_config import ppo_discount
from simulation.policy.training_prep.ppo_rollout import raw_action_distribution, stair_gae


class SequentialCollector:
    """Keep one prepared decision and all ongoing episodes between PPO windows."""

    def __init__(self, env, policy):
        self.env, self.policy = env, policy
        device = env.device
        courses = env.courses
        self.origin = torch.tensor([(0., lane, c.spawn_floor_z) for lane, c in zip(env.lanes, courses)],
                                   device=device, dtype=torch.float32)
        self.scale = self.origin.new_tensor([(c.truth["finish_x_m"], c.half_width, 1.) for c in courses])
        # Keep the PPO 50 input width, with the correct direction for each lane.
        self.static = torch.tensor([[*(float(c.kind == k) for k in COURSE_ORDER), c.rise_m / .15]
                                    for c in courses], device=device)
        self.horizon = torch.tensor([round(c.horizon_s * PHYSICS_HZ) for c in courses], device=device)
        self.start_x = torch.tensor([c.truth["start_x_m"] for c in courses], device=device)
        self.observation = None

    @torch.inference_mode(False)
    @torch.no_grad()
    def reset(self, seed, rollout):
        self.env.gpu_reset(self.policy, seed, rollout)
        self.observation = self.policy.observe(self.env.tick, **self.env.observe())

    def _critic_input(self, body, critic):
        env = self.env
        torso = env.state["torso_pose"]
        remaining = (1. - env.gpu_tracker.tick.double() / self.horizon).clamp_min(0.).to(body.dtype)
        base = torch.cat((body, remaining[:, None], self.static, (torso[:, :3] - self.origin) / self.scale), dim=1)
        if not isinstance(critic, StairCritic) or critic[0].in_features == LEGACY_WIDTH:
            return base
        velocity, feet = env.state["torso_vel"], env.state["foot_pose"]
        if critic[0].in_features == HEADING_WIDTH:
            return append_context(base, critic, torso, velocity, feet, (), ())
        q = torso[:, 3:7]
        cross = 2 * torch.linalg.cross(q[:, 1:], velocity[:, :3])
        local_velocity = velocity[:, :3] - q[:, :1] * cross + torch.linalg.cross(q[:, 1:], cross)
        return torch.cat((base, local_velocity, env.gpu_tracker.terrain_features(feet)), dim=1)

    @torch.inference_mode(False)
    @torch.no_grad()
    def collect(self, critic, log_std, net, steps=420):
        from simulation.isaaclab.stair_gpu_judge import REASONS

        env, policy = self.env, self.policy
        if self.observation is None or steps <= 0:
            raise ValueError("Reset the sequential collector before collecting a positive number of steps")
        count = len(env.courses)
        start_tick = env.tick
        start_reads = policy.rtx_reads if start_tick else 0
        start_exposures = policy.lane_exposure_count if start_tick else 0
        log_std = log_std.detach().clone()
        hardware = torch.zeros(3, dtype=torch.long, device=env.device)
        initial = {key: getattr(env.gpu_tracker, key).long().clone() for key in PROGRESS}
        storage = {}
        for index in range(steps):
            body, depth = self.observation
            features = self._critic_input(body, critic)
            distribution = raw_action_distribution(net(body, depth), log_std)
            raw = distribution.sample()
            row = dict(critic_input=features, depth_history=depth, raw_action=raw,
                       old_log_prob=distribution.log_prob(raw), value=critic(features).reshape(-1),
                       episode_tick=env.gpu_tracker.tick.clone(),
                       before_first_riser=env.state["torso_pose"][:, 0] < self.start_x)
            policy.record_actions(raw)
            step = env.gpu_step(raw, policy)
            terms = step["reward_terms"]
            row.update(reward=terms.sum(dim=1).to(body.dtype), reason=step["reason"],
                       terminal_tick=step["terminal_tick"])
            hardware += step["hardware"].sum(dim=0)
            row.update({key: step[key] for key in DIAGNOSTICS})
            for key, item in row.items():
                if index == 0:
                    storage[key] = item.new_empty((steps, *item.shape))
                storage[key][index].copy_(item)
            # The prepared observation is the *actual* next decision, both for
            # critic bootstrapping here and for the next actor after an update.
            self.observation = policy.observe(env.tick, **env.observe())
            if (index + 1) % 70 == 0:
                print(f"Rollout {index+1}/{steps} decisions per lane", flush=True)

        terminal = storage["reason"] != 0
        value = storage["value"]
        bootstrap = torch.zeros_like(value[-1])
        continuing = ~terminal[-1]
        body, _ = self.observation
        next_features = self._critic_input(body, critic)
        bootstrap[continuing] = critic(next_features[continuing]).reshape(-1)
        next_value = torch.where(terminal, 0., torch.cat((value[1:], bootstrap[None])))
        valid = torch.ones_like(terminal)
        advantage, returns = stair_gae(storage["reward"], value, next_value, terminal, valid,
                                       gamma=ppo_discount(), gae_lambda=.95)
        cuts = torch.zeros_like(terminal)
        cuts[-1] = continuing
        storage.update(terminal=terminal, batch_cut=cuts, next_value=next_value,
                       advantage=advantage, returns=returns, valid=valid)
        if env.tick - start_tick != steps * POLICY_TICKS:
            raise RuntimeError("Sequential rollout did not advance exactly ten physics ticks per decision")
        metrics = rollout_metrics(env.courses, storage, initial)
        batch = {key: data.flatten(0, 1) for key, data in storage.items()}
        batch["body_history"] = batch["critic_input"][:, :body.shape[1]]
        batch["slot"] = torch.arange(count, device=env.device).repeat(steps)
        batch["decision_width"] = count
        counts = torch.bincount(batch["reason"].long(), minlength=len(REASONS)).tolist()
        outcomes = {reason: n for reason, n in zip(REASONS[1:], counts[1:], strict=True) if n}
        return batch, dict(
            transitions=count * steps, start_tick=start_tick, end_tick=env.tick, engine_ticks=env.tick - start_tick,
            depth_frames=policy.rtx_reads - start_reads, lane_exposures=policy.lane_exposure_count - start_exposures,
            outcomes=outcomes,
            success_terminated=outcomes.get("complete", 0),
            hardware_terminations=dict(total=outcomes.get("hardware_limit_exceeded", 0),
                                       **dict(zip(("position", "torque", "speed"), hardware.tolist(), strict=True))),
            **metrics,
        )
