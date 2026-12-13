"""Heading, direct-command exposure and critic migration for the round-two successor."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from simulation.isaaclab.stair_course import PHYSICS_DT
from simulation.isaaclab.stair_critic_context import (HEADING, HEADING_WIDTH, align_critic_adam,
                                                      append_context, make_stair_critic)
from simulation.isaaclab.stair_domain import sample
from simulation.isaaclab.stair_heading_phase import HEADING_V2
from simulation.isaaclab.stair_heading_reward import StairHeadingReward
from simulation.isaaclab.stair_random_command import REACQUIRE_ENTRY, EpisodeCommands, milestone_command_spec
from simulation.isaaclab.stair_straight_exposure import MODE, balance_entry_pose, direct_lanes
from simulation.isaaclab.test_stair_heading_reward import poses


def test_heading_does_not_saturate_in_stand_or_straight_but_excludes_steering():
    angles = np.array([0., .9, -12., 12., -24., 24., -36., 36.])
    y = np.array([0., .03, -.12, .12, -.24, .24, -.36, .36])
    q = poses(y, angles)
    ticks = np.array([10] * len(q))
    for cmd in ([0., 0., 0.], [.35, 0., 0.]):
        shaped = StairHeadingReward(q, np.zeros(len(q)), HEADING_V2)
        costs = shaped.action_penalties(np.broadcast_to(q, (10, *q.shape)), ticks, [cmd] * len(q))
        np.testing.assert_array_equal(costs[:2], 0.)
        np.testing.assert_allclose(costs[2::2], costs[3::2])
        assert np.all(np.diff(costs[2::2, :2], axis=0) < 0.)
        np.testing.assert_allclose(costs[2, :2], -PHYSICS_DT * 10 * np.array([.10, .08]))
    for cmd in ([.35,.02,0.], [.35,0.,-.05], [-.1,0.,0.]):
        shaped = StairHeadingReward(q, np.zeros(len(q)), HEADING_V2)
        np.testing.assert_array_equal(shaped.action_penalties(q[None], np.ones(len(q), int), [cmd] * len(q)), 0.)


def test_zero_value_and_adam_migration_heading_is_a_critic_only_input(monkeypatch):
    monkeypatch.delenv("G1_STAIR_CRITIC_CONTEXT", raising=False)
    legacy = make_stair_critic("cpu")
    optimizer = torch.optim.Adam(legacy.parameters(), amsgrad=True)
    features = torch.randn(6, 776)
    legacy(features).sum().backward()
    optimizer.step()
    monkeypatch.setenv("G1_STAIR_CRITIC_CONTEXT", HEADING)
    new = make_stair_critic("cpu")
    first_weight = new[0].weight
    new.load_state_dict(legacy.state_dict())
    restored = torch.optim.Adam(new.parameters(), amsgrad=True)
    restored.load_state_dict(optimizer.state_dict())
    align_critic_adam(restored, new)
    assert new[0].weight is first_weight and new[0].in_features == HEADING_WIDTH
    torch.testing.assert_close(new[0].weight[:, :776], legacy[0].weight, rtol=0., atol=0.)
    for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        state = restored.state[first_weight][k]
        torch.testing.assert_close(state[:, :776], optimizer.state[legacy[0].weight][k], rtol=0., atol=0.)
        assert torch.count_nonzero(state[:, 776:]) == 0
    assert torch.count_nonzero(new[0].weight[:, 776:]) == 0
    assert restored.state[first_weight]["step"] == optimizer.state[legacy[0].weight]["step"]
    yaw_deg = np.array([-179., -15., 0., 15., 90., 179.])
    torso = torch.tensor(poses(np.zeros(6), yaw_deg)).float()
    combined = append_context(features, new, torso, None, None, None, None)
    expected = torch.as_tensor(np.c_[np.sin(np.deg2rad(yaw_deg)), np.cos(np.deg2rad(yaw_deg)) - 1.]).float()
    torch.testing.assert_close(combined[:, -2:], expected)
    torch.testing.assert_close(combined[:,:-2], features, atol=0., rtol=0.)
    torch.testing.assert_close(new(combined), legacy(features), rtol=1.e-5, atol=1.e-7)
    new(combined).sum().backward()
    restored.step()
    assert torch.count_nonzero(first_weight[:, -2:]) > 0


def test_all_geometry_slots_receive_both_exposures_with_balanced_pose_quadrants():
    seed = 31001
    for first in (320, 322):
        np.testing.assert_array_equal(direct_lanes(seed, first, 75), ~direct_lanes(seed, first+1, 75))
        for update in (first, first+1):
            mask = direct_lanes(seed, update, 75)
            old = sample("entry-pose-v1", seed, update, 75, 1)
            rows = [r.copy() for r in old]
            balance_entry_pose(rows, seed, update)
            np.testing.assert_array_equal(np.abs([[r["y_m"], r["yaw_rad"]] for r in rows]),
                                          np.abs([[r["y_m"], r["yaw_rad"]] for r in old]))
            quadrant = np.array([int(r["y_m"]>0) + 2*int(r["yaw_rad"]>0) for r in rows])
            for group in (mask, ~mask):
                counts = np.bincount(quadrant[group], minlength=4)
                assert len(rows)==75 and counts.max()-counts.min() <= 1
                for bit in (1, 2):
                    sign = (quadrant[group] & bit) != 0
                    assert abs(int(sign.sum()) - int((~sign).sum())) <= 1
                assert np.max(np.abs([r["y_m"] for r in rows])) <= .10
                assert np.max(np.abs([r["yaw_rad"] for r in rows])) <= np.deg2rad(10.)


def test_direct_command_mask_external_holds_and_gated_recovery_are_replayable():
    count, seed, update = 75, 31001, 321
    class Gate:
        def __init__(self, n, camera, *, recover_to_view):
            assert recover_to_view
            self.last = [{} for _ in range(n)]
        def command(self, tick, desired, gravity, angular, relative_feet):
            returned = np.zeros_like(desired)
            for i in self.active_indices:
                returned[i] = [-.10, .01, -.20]
                self.last[i] = {"phase": "reacquire"}
            return returned
    spec = dict(mode=REACQUIRE_ENTRY, seed=seed, rollout=update)
    with patch("simulation.isaaclab.stair_entry_readiness_v4.WaypointEntryReadiness", Gate), \
            patch("simulation.isaaclab.stair_random_command.relative_ankle_poses", return_value=None):
        source = EpisodeCommands(count, {}, dict(spec, straight_exposure=MODE))
        nominal = EpisodeCommands(count, {}, spec)
        env = SimpleNamespace(state={}, active=np.ones(count, bool))
        imu = torch.zeros(count, 3)
        direct = source.operator_mix.direct
        assert direct.sum() in (37, 38) and nominal.operator_mix is None
        np.testing.assert_array_equal(source.schedule.targets, nominal.schedule.targets)
        for env.tick in (0, 500, *source.operator_mix.stops[0], 14990):
            got = source.command(env, imu, imu).numpy()
            expected = source.schedule.requested(env.tick)
            expected[source.operator_mix.hold(env.tick)] = 0.
            np.testing.assert_array_equal(got[direct], expected[direct])
            assert all(source.gate.last[i]["phase"] == "straight_operator" for i in np.flatnonzero(direct))
            np.testing.assert_allclose(got[~direct], np.tile([-.1,.01,-.2], (sum(~direct), 1)))
        stop = source.operator_mix.stops
        assert np.all(stop[:, 0] + 1250 < stop[:, 1]) and np.all(stop[:, 1] < 15000)
        assert milestone_command_spec(source.metadata(), count) == {**spec, "straight_exposure":MODE}
        bad = source.metadata()
        bad["straight_operator"]["gate_free_lanes"][0] ^= True
        with pytest.raises(ValueError, match="assignments"):
            milestone_command_spec(bad, count)
