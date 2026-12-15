# Author: Codex
"""Drive one real PhysX scene and compare the two sequential ledgers on every candidate."""
from collections import Counter
from unittest.mock import patch

import numpy as np
import torch

from simulation.isaaclab.stair_gpu_judge import REASONS, PhysXContactReducer, SequentialGPUJudge
from simulation.isaaclab.stair_sequential import TERMS, hardware_trip
from simulation.isaaclab.stair_vector_collect import _capture_policy_depth, _reset_inputs


@torch.no_grad()
def compare_physx(env, policy, actor, seed):
    env.reset(training_domain=(seed, 3))
    _reset_inputs(policy, "train", {"seed": seed, "rollout": 3}, None)
    contacts = PhysXContactReducer(env)
    judge = SequentialGPUJudge(env.courses, env.all_masses, env.device)
    expected = np.zeros((env.count, len(TERMS)))
    cpu_sums, gpu_sums = np.zeros_like(expected), np.zeros_like(expected)
    counts = np.zeros_like(expected, dtype=np.int64)
    cpu_reason = np.zeros(env.count, dtype=np.int64)
    reports = []
    measured_depth = []
    active_samples = 0
    diag = dict(raw_contact_ticks=0, contacting_lane_ticks=0)
    max_error = np.zeros(len(TERMS))
    gpu_counts = torch.zeros_like(env.excess)

    def record(i, values, reason):
        expected[i] = [values.get(name, 0.) for name in TERMS]
        cpu_reason[i] = REASONS.index(reason)

    for i, tracker in enumerate(env.trackers):
        def step(*args, i=i, fn=tracker.step, **kwargs):
            values, reason = fn(*args, **kwargs)
            record(i, values, reason)
            return values, reason

        def terminate(reason, i=i, fn=tracker.terminate):
            values = fn(reason)
            if reason == "hardware_limit_exceeded":
                record(i, values, reason)
            return values

        tracker.step, tracker.terminate = step, terminate

    native = env._substep_data

    def compare_input(before, candidate):
        nonlocal gpu_counts, active_samples, gpu_terms, gpu_reason
        expected.fill(0)
        cpu_reason.fill(0)
        active_samples += int(env.active.sum())
        states, groups = native(before, candidate)
        gpu_counts, trip = hardware_trip(candidate["q"], candidate["dq"], candidate["torque"],
                                         env.position_trip_bounds, env.joints.speed, env.joints.torque, gpu_counts)
        np.testing.assert_array_equal(states["invalid"][:, 0], trip.any(dim=(0, 2)).cpu().numpy())
        sample = env.tick % 10 == 1
        reduced = contacts.read(before, candidate, trip.any(dim=(0, 2)), sample=sample)
        diag["raw_contact_ticks"] += int(any(group[3].any() for group in groups))
        diag["contacting_lane_ticks"] += int(((reduced[0].sum(dim=(1, 2)) > 0) & env.active_t).sum())
        gpu_terms, gpu_reason = judge.step(candidate, env.lanes_t, *reduced, env.active_t, trip.any(dim=(0, 2)),
                                           raw=raw if sample else None, moments=contacts.moments)
        return states, groups

    def compare_tick(world):
        actual = gpu_terms.cpu().numpy()
        reasons = gpu_reason.cpu().numpy()
        np.testing.assert_array_equal(reasons, cpu_reason, err_msg=f"termination reason at tick {world.tick}")
        np.testing.assert_array_equal(actual != 0, expected != 0, err_msg=f"reward count at tick {world.tick}")
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-5, err_msg=f"reward at tick {world.tick}")
        np.testing.assert_array_equal(judge.tick.cpu().numpy(), world.accepted_ticks)
        np.testing.assert_array_equal(judge.reached.cpu().numpy(), [t.reached for t in world.trackers])
        for slot in np.flatnonzero(cpu_reason):
            reports.append(dict(slot=int(slot), terminal_tick=world.tick, reason=REASONS[cpu_reason[slot]]))
        cpu_sums[:] += expected
        gpu_sums[:] += actual
        counts[:] += expected != 0
        np.maximum(max_error, np.abs(cpu_sums - gpu_sums).max(axis=0), out=max_error)
        _capture_policy_depth(world, policy, None, measured_depth, None)

    gpu_reason = gpu_terms = None
    _capture_policy_depth(env, policy, None, measured_depth, None)
    with patch.object(env, "_substep_data", compare_input):
        while env.active.any():
            body, depth = policy.observe(env.tick, **env.observe())
            raw = body.new_zeros(env.count, 29)
            raw[env.active_t] = actor(body[env.active_t], depth[env.active_t])
            policy.record_actions(raw)
            env.advance(raw, after_substep=compare_tick)
    if len(reports) != env.count or max_error.max() > 1e-5 or not diag["contacting_lane_ticks"]:
        raise AssertionError("Incomplete live PhysX parity or cumulative reward mismatch")
    return dict(lanes=env.count, stage=1, model="PPO 50", ticks=env.tick, compared_lane_ticks=active_samples,
                **diag, matched_terminals=reports, outcomes=dict(Counter(row["reason"] for row in reports)),
                matched_reward_events=dict(zip(TERMS, counts.sum(axis=0).tolist())),
                max_lane_cumulative_error=dict(zip(TERMS, max_error.tolist())))


@torch.no_grad()
def verify_live_lane_resets(env, policy, seed):
    """Four-lane Isaac probe with nonzero motion/effort in rows not selected for reset."""
    from simulation.isaaclab.stair_domain import sample
    from simulation.isaaclab.stair_reset_readback import reset_error
    from simulation.isaaclab.stair_vector_collect import _reset_inputs

    env.reset(training_domain=(seed, 17))
    _reset_inputs(policy, "train", {"seed": seed, "rollout": 17}, None)
    policy.capture_lanes(env, 0)
    policy.observe(0, **env.observe())
    policy.record_actions(env.state["q"].new_full((env.count, 29), .1))
    ids, keep = env.indices[[1, 3]], env.indices[[0, 2]]
    view = env.view

    def state():
        return [get().clone() for get in (
            view.get_root_transforms, view.get_root_velocities, view.get_dof_positions, view.get_dof_velocities,
            view.get_dof_actuation_forces, view.get_masses, view.get_inertias, view.get_coms,
            env.domain.witness.get_material_properties)]

    def unchanged(before, after):
        for a, b in zip(before, after, strict=True):
            ix = keep.to(a.device)
            torch.testing.assert_close(b[ix], a[ix], rtol=0, atol=0)

    q, root = env.state["q"], env.state["root"]
    env._write_state(root, q + .001, torch.full_like(q, .013), torch.full_like(q, .7))
    for tick in range(1, 11):
        env.sim.step(render=False)
        env.tick += 1
        env.robot.update(.002)
        env.state = env._read_state()
        if tick == 7:
            before = state()
            env.place_reset_lanes(ids)
            policy.suspend_lanes(ids)
            after = state()
            unchanged(before, after)
            for tensor in (after[1], after[3], after[4]):
                torch.testing.assert_close(tensor[ids], torch.zeros_like(tensor[ids]), rtol=0, atol=1e-6)
        if tick == 10:
            before = state()
            masses = env.reset_lanes(ids)
            policy.reset_lanes(ids, tick)
            after = state()
            unchanged(before, after)
            host_ids = ids.cpu()
            torch.testing.assert_close(after[2][ids], env.reset_joints[ids], rtol=0, atol=0)
            for tensor in (after[1], after[3], after[4]):
                torch.testing.assert_close(tensor[ids], torch.zeros_like(tensor[ids]), rtol=0, atol=1e-6)
            torch.testing.assert_close(after[5][host_ids].sum(dim=1).to(env.device), masses)
            draws = sample(env.domain.profile, seed, 17, len(ids), env.domain.mass.shape[1],
                           lane_episodes=[(slot, 1) for slot in host_ids.tolist()])
            dom = env.domain
            scale = dom.mass.new_tensor([s["link_mass_scale"] for s in draws])
            torch.testing.assert_close(after[5][host_ids], dom.mass[host_ids] * scale)
            torch.testing.assert_close(after[6][host_ids], dom.inertia[host_ids] * scale[..., None])
            scale = dom.com.new_tensor([s["link_com_offset_scale"] for s in draws])
            torch.testing.assert_close(after[7][host_ids, :, :3], dom.com[host_ids, :, :3] * scale)
            for key, base in (("kp", dom.kp), ("kd", dom.kd)):
                gains = getattr(env.joints, key)[ids]
                torch.testing.assert_close(gains, base * base.new_tensor([s[key + "_scale"] for s in draws]))
            mu = after[-1].new_tensor([s["terrain_mu"] for s in draws])
            torch.testing.assert_close(after[-1][host_ids, 0, :2], mu[:, None].expand(-1, 2), rtol=0, atol=1e-6)
            setup = env.reset_metadata["baseline_torso_xy_yaw"]
            baseline = root.new_tensor(setup)[ids]
            delta = root.new_tensor([(0., s["y_m"], s["yaw_rad"]) for s in draws])
            errors = reset_error(env.state["torso_pose"][ids], baseline, delta)
            torch.testing.assert_close(errors, torch.zeros_like(errors), rtol=0, atol=5e-5)
        policy.capture_lanes(env, tick)
    _, depth = policy.observe(10, **env.observe())
    torch.testing.assert_close(depth[ids], policy.latest[2][ids, None].expand_as(depth[ids]), rtol=0, atol=0)
    assert (depth[ids] < 1).flatten(1).any(dim=1).all()
    for history in policy.histories:
        for x in history:
            torch.testing.assert_close(x[ids], history[-1][ids], rtol=0, atol=0)
    assert policy.rtx_reads == 2 and policy.lane_exposure_count == env.count + len(ids)
    return dict(reset_lanes=ids.tolist(), unchanged_lanes=keep.tolist(), reset_tick=7, first_observation_tick=10,
                max_entry_error=float(errors.max()), rtx_reads=policy.rtx_reads,
                lane_exposures=policy.lane_exposure_count)
