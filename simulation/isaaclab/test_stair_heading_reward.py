# Author: Codex (IIC)
"""Check training-only straight-stair costs at the accepted 500 Hz physics clock."""
import unittest

import numpy as np

from simulation.isaaclab.stair_course import PHYSICS_DT
from simulation.isaaclab.stair_heading_reward import HEADING_REWARD_SPEC, StairHeadingReward


def poses(y, yaw):
    y, yaw = np.broadcast_arrays(y, np.deg2rad(yaw))
    values = np.zeros((*y.shape, 7), dtype=float)
    values[..., 1] = y
    values[..., 3] = np.cos(yaw/2.)
    values[..., 6] = np.sin(yaw/2.)
    return values


class HeadingRewardTests(unittest.TestCase):
    def test_mirrored_course_offsets_deadbands_and_wrap(self):
        centers = np.array([0., 80., -104., 168.])
        reset = poses(centers + [.12, -.12, .02, -.02], [15., -15., .7, -.7])
        state = StairHeadingReward(reset, centers)
        result = state.action_penalties(np.broadcast_to(reset, (10, *reset.shape)), [10]*4, [[.25,0,0]]*4)
        np.testing.assert_allclose(result, PHYSICS_DT*10*np.array([[-.1,-.08,0.]]*2 + [[0.,0.,0.]]*2))
        near_pi = StairHeadingReward(poses([0.], [179.]), [0.])
        result = near_pi.action_penalties(poses(np.zeros((500,1)), -179.), [500], [[.5,0,0]])
        self.assertGreater(abs(near_pi.filtered_yaw[0]), np.deg2rad(178.))
        self.assertAlmostEqual(result[0,0], -.1)

    def test_inactive_rejected_and_end_of_interval_are_isolated(self):
        reset = poses([0.,0.,0.], [15.,15.,15.])
        samples = np.broadcast_to(reset, (10, *reset.shape)).copy()
        samples[2:,1,:] = np.nan
        samples[:,2,:] = np.nan
        state = StairHeadingReward(reset, np.zeros(3))
        result = state.action_penalties(samples, [10,2,0], [[.5,0.,0.]]*3)
        np.testing.assert_allclose(result[:,0], -.10 * PHYSICS_DT * np.array([10,2,0]))
        self.assertFalse(np.any(result[:,1:]))
        with self.assertRaisesRegex(ValueError,"physics clocks"):
            state.action_penalties(samples,[11,0,0],[[.5,0,0]]*3)

    def test_normal_weight_transfer_and_persistent_mirrored_sway(self):
        t = np.arange(1500) * PHYSICS_DT
        transfer = np.sin(2*np.pi*t/.72)
        amplitudes = np.array([.02, -.02, .11, -.11])
        y = transfer[:,None]*amplitudes
        samples = poses(y, np.zeros_like(y))
        state = StairHeadingReward(samples[0], np.zeros(4))
        costs = state.action_penalties(samples, [len(t)]*4, [[.35,0,0]]*4)
        np.testing.assert_array_equal(costs[:2], np.zeros((2,3)))
        self.assertLess(costs[2,2], -.01)
        np.testing.assert_allclose(costs[2], costs[3])
        monotone = poses(np.linspace(0., .16, 300)[:,None], 0.)
        state = StairHeadingReward(monotone[0], [0.])
        costs = state.action_penalties(monotone, [len(monotone)], [[.35,0,0]])
        self.assertLess(costs[0,1], 0.)
        self.assertEqual(costs[0,2], 0.)

    def test_one_sample_stance_and_operator_intent(self):
        reset = poses(np.zeros(4), np.zeros(4))
        state = StairHeadingReward(reset, np.zeros(4))
        transient = poses(np.zeros((1,4)), np.full((1,4), 12.))
        straight = [[.25,0.,0.]]*4
        np.testing.assert_array_equal(state.action_penalties(transient, [1]*4, straight), np.zeros((4,3)))
        samples = np.broadcast_to(poses([.1]*4, [12.]*4), (350,4,7))
        cmds = [[.35,0,0],[0,0,0],[.35,.03,0],[.35,0,-.1]]
        result = state.action_penalties(samples,[350]*4,cmds)
        self.assertLess(result[0,0], 0.)
        np.testing.assert_array_equal(result[1:], np.zeros((3,3)))
        np.testing.assert_allclose(state.filtered_yaw, state.filtered_yaw[0])
        reinitialized = StairHeadingReward(reset, np.zeros(4))
        np.testing.assert_array_equal(reinitialized.action_penalties(reset[None,:,:], [1]*4, straight), np.zeros((4,3)))

    def test_pose_rotation_pitch_and_roll_and_interval_partition(self):
        # Roll about the body's forward axis and pitch about +Y preserve yaw=0.
        half=np.deg2rad([11.,12.])/2.
        cr,cp = np.cos(half)
        sr,sp = np.sin(half)
        reset = np.array([[0,0,1,cp*cr,cp*sr,sp*cr,-sp*sr]], dtype=float)
        state = StairHeadingReward(reset, [0.])
        self.assertAlmostEqual(state.filtered_yaw[0], 0.)
        samples = poses(np.linspace(0.,.15,200)[:,None],np.linspace(0.,18.,200)[:,None])
        spec = HEADING_REWARD_SPEC
        costs = state.action_penalties(samples,[200],[[.5,0,0]])
        other = StairHeadingReward(reset, [0.])
        parts = sum(other.action_penalties(rows,[len(rows)],[[.5,0,0]]) for rows in np.split(samples,20))
        np.testing.assert_allclose(parts, costs)
        self.assertGreaterEqual(costs[0,0], -200*PHYSICS_DT*spec["yaw_max_cost_per_s"])

    def test_collector_credits_external_request_when_local_entry_gate_holds(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import torch
        from simulation.isaaclab.stair_course import Course
        from simulation.isaaclab.stair_vector_collect import collect_vector_rollout

        # The gate delivers zero while the operator requests straight. Lane 1 rejects
        # its only physics candidate. Both action intervals have a terminal reward.
        def collect(enabled):
            env = SimpleNamespace(device="cpu", tick=0, lanes=np.array([0., 8.]),
                                  active=np.ones(2, dtype=bool), accepted_ticks=np.zeros(2, dtype=int))
            env.courses = [Course("up",.05), Course("down",.2)]
            env.state = {"torso_pose": torch.tensor(poses([.15,8.15],[18,18]), dtype=torch.float32)}
            env.trackers = [SimpleNamespace(up=None, down=None, report=lambda:{}) for _ in env.courses]
            env.reset = lambda **kw: None
            env.camera = SimpleNamespace(reset=lambda:None)
            env.command_source = SimpleNamespace(nominal=np.array([[.35,0.,0.]]*2), metadata=lambda:{})
            env.observe = lambda: {"command": torch.zeros(2,3)}
            env.terminations = ["deadline","hardware_limit_exceeded"]
            def advance(raw, *, after_substep):
                env.tick += 1
                env.accepted_ticks[0] += 1
                env.active[:] = False
                after_substep(env)
                return dict(reward_terms=[{"unfinished": -3.} for _ in env.courses], terminal=env.terminations,
                            rejected_candidates=[None,None], mapped_target=raw, position_target=raw, applied_target=raw)
            env.advance = advance
            policy = Mock()
            policy.exposure_due.return_value = False
            policy.observe.return_value = torch.zeros(2,2), torch.zeros(2,1)
            def net(body,depth):
                return torch.zeros(len(body),29)
            return collect_vector_rollout(env,env.courses,None,lambda x: x[:,:1]*0,torch.zeros(29),net,policy,
                                          heading_penalty=enabled)

        plain, _, old = collect(False)
        batch, reports, meta = collect(True)
        self.assertNotIn("heading_penalty",plain)
        self.assertNotIn("heading_penalty_enabled",old)
        self.assertIs(meta["heading_penalty_enabled"],True)
        self.assertEqual(reports[0]["forward_command_steps"],0)
        for lane, expected in enumerate([-.18*PHYSICS_DT, 0.]):
            self.assertAlmostEqual(batch["heading_penalty"][lane].item(), expected)
            self.assertAlmostEqual(reports[lane]["reward"]-sum(plain["reward"][lane:lane+1]).item(),expected)
        torch.testing.assert_close(batch["reward"],plain["reward"]+batch["heading_penalty"])
        torch.testing.assert_close(batch["returns"],batch["reward"])
