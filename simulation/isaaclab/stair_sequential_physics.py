# Author: Codex
"""500 Hz device-side training path for the sequential stair scene."""
import torch

from simulation.isaaclab.stair_command import ARRIVAL_PROTOCOL
from simulation.isaaclab.stair_gpu_judge import PhysXContactReducer, SequentialGPUJudge
from simulation.isaaclab.stair_sequential import TERMS, hardware_trip
from simulation.isaaclab.stair_vector_collect import _reset_inputs
from simulation.isaaclab.stair_vector_env import DT, POLICY_TICKS


class SequentialPhysics:
    def __init__(self, env):
        self.env = env
        self.contacts = PhysXContactReducer(env)
        courses = env.courses
        if any(c.command_protocol != ARRIVAL_PROTOCOL or hasattr(c, "long_forward_ticks") for c in courses):
            raise ValueError("Sequential training expects arrival-latched course commands")
        self.start = env.lanes_t.new_tensor([round(c.command_start_s / DT) for c in courses], dtype=torch.long)
        self.speed = env.lanes_t.new_tensor([c.speed_m_s for c in courses])

    def __getattr__(self, name):
        return getattr(self.env, name)

    def gpu_reset(self, policy, seed, rollout):
        env = self.env
        env.reset(training_domain=(seed, rollout))
        _reset_inputs(policy, "train", {"seed": seed, "rollout": rollout}, None)
        self.gpu_tracker = SequentialGPUJudge(env.courses, env.all_masses, env.device)
        policy.capture_lanes(env, 0)

    def observe(self):
        judge = self.gpu_tracker
        cmd = self.speed.new_zeros(self.count, 3)
        cmd[:, 0] = torch.where((judge.tick >= self.start) & ~judge.destination, self.speed, 0.)
        return self.env.observe(cmd)

    @torch.no_grad()
    def gpu_step(self, raw, policy):
        env, judge = self.env, self.gpu_tracker
        env._targets(raw)
        start = env.tick
        reasons = torch.zeros_like(judge.tick)
        terminal_tick = torch.zeros_like(reasons)
        hardware = torch.zeros((env.count, 3), device=env.device, dtype=torch.bool)
        terms = torch.zeros((env.count, len(TERMS)), device=env.device, dtype=torch.float64)
        finite = torch.ones((), device=env.device, dtype=torch.bool)
        for substep in range(POLICY_TICKS):
            before = env.state
            active = env.active_t
            target = torch.where(substep < env.delay_ticks, env.old_target, env.previous_target)
            requested = env.joints.kp * (target - before["q"]) - env.joints.kd * before["dq"]
            torque = requested.clamp(-env.joints.torque, env.joints.torque)
            env.view.set_dof_actuation_forces(torch.where(active[:, None], torque, 0.).contiguous(), env.indices)
            env.domain.push_lanes(judge.tick + 1, active)
            env.sim.step(render=False)
            env.tick += 1
            env.robot.update(DT)
            candidate = env._read_state()
            state_fields = torch.cat([v.reshape(env.count, -1) for v in candidate.values()], dim=1)
            finite &= (torch.isfinite(state_fields).all(dim=1) | ~active).all()
            counts, trip = hardware_trip(candidate["q"], candidate["dq"], candidate["torque"],
                                         env.position_trip_bounds, env.joints.speed, env.joints.torque, env.excess)
            env.excess = counts
            flags = trip.any(dim=2).T
            invalid = flags.any(dim=1) & active
            # hardware_trip orders the three axes as position, speed, torque.
            hardware |= flags[:, [0, 2, 1]] & invalid[:, None]
            next_age = judge.tick + 1
            sample = substep == 0
            loads, speed_force, floor, impact = self.contacts.read(before, candidate, invalid, sample=sample)
            tick_terms, reason = judge.step(candidate, env.lanes_t, loads, speed_force, floor,
                                           impact, active, invalid, raw=raw if sample else None,
                                           moments=self.contacts.moments)
            terms += tick_terms
            done = active & (reason != 0)
            terminal_tick = torch.where(done, next_age, terminal_tick)
            reasons = torch.where(done, reason, reasons)
            env.state = candidate
            env.active_t = active & ~done
            if substep < POLICY_TICKS - 1:
                ids = done.nonzero().flatten()
                if ids.numel():
                    env.place_reset_lanes(ids)
                    policy.suspend_lanes(ids)
            else:
                # Snapshot final episode progress before a lane-local reset.
                progress = dict(level=judge.level.clone(), reached=judge.reached.clone(),
                                destination=judge.destination.clone(), start_paid=judge.start_paid.clone())
                # The first observation, camera exposure and new action share the
                # first policy boundary after the terminal physics sample.
                ids = (reasons != 0).nonzero().flatten()
                if ids.numel():
                    masses = env.reset_lanes(ids)
                    judge.reset(ids, masses)
                    policy.reset_lanes(ids, env.tick)
                env.active_t.fill_(True)
            policy.capture_lanes(env, env.tick)
        if env.sim.current_time_step_index - env.engine_start != start + POLICY_TICKS:
            raise RuntimeError("Unexpected PhysX clock advance")
        if not finite:
            raise FloatingPointError("Nonfinite active PhysX state")
        return dict(reward_terms=terms, reason=reasons, terminal_tick=terminal_tick, hardware=hardware,
                    **progress, **judge.policy_metrics)
