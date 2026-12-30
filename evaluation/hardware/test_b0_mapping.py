# Author: Codex (IIC)
"""Check the zero-speed actor and SDK coordinate systems without opening DDS."""
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from evaluation.hardware import b0_replay, pc2_stairs as pc


class B0Mapping(unittest.TestCase):
    def test_axis_markers_through_actor_history_and_motor_frame(self):
        # Deliberately use different serialization, network and motor orders.
        # Make each axis distinguishable even for symmetric gains and zero waist offsets.
        sdk = np.array(pc.ACTOR_TO_SDK)
        signs = np.where((sdk >= 12) & (sdk < 15), -1., 1.)
        slots = np.roll(np.arange(29), 7)
        ids = np.arange(1, 30)
        home, scale = ids * .001, .2 + ids * .001
        kp, kd = 10. + ids, .5 + ids * .01
        fields = dict(q_default_rad=home, action_scale_rad=scale, kp_nm_per_rad=kp,
                      kd_nm_per_rad_s=kd, actor_to_physx_sign=signs[np.argsort(sdk)],
                      position_lower_rad=-np.ones(29), position_upper_rad=np.ones(29),
                      position_trip_urdf_bounds_rad=np.tile([-1., 1.], (29, 1)),
                      max_speed_rad_s=np.full(29, 10.), max_motor_torque_nm=np.full(29, 30.))
        hw = {key: value[slots].tolist() for key, value in fields.items()}
        hw["order_physx"] = [b0_replay.JOINT_NAMES[j]+"_joint" for j in slots]
        hw["actor_indices"] = np.argsort(sdk)[slots].tolist()
        policy = pc.B0.__new__(pc.B0)
        with patch.object(b0_replay, "checked", return_value=json.dumps(hw)):
            pc.JointLayout.__init__(policy, {})
        controller = pc.StairController(policy)
        np.testing.assert_array_equal(policy.neutral, home[sdk]*signs)
        np.testing.assert_array_equal(policy.scale, scale[sdk])
        action = np.arange(1, 30) * .0001
        policy.infer = Mock(return_value=action)
        q, dq = home + ids*.00001, ids*.001
        sample = q, dq, np.zeros(29), np.array([1., 0., 0., 0.]), np.zeros(3)
        image = np.full((18, 32), .8, np.float32)
        for _ in range(pc.HISTORY_CYCLES):
            self.assertIsNone(controller.observe(*sample, image, "hold", owned=False, speed=.3))
        frame = controller.observe(*sample, None, "hold", owned=True, speed=.3)
        expected = home.copy()
        expected[sdk] += signs * scale[sdk] * action
        np.testing.assert_allclose(frame.q, expected, atol=1.e-12, rtol=0)
        np.testing.assert_array_equal(frame.kp, kp)
        np.testing.assert_array_equal(frame.kd, kd)
        controller.accept(frame, "hold", decision=False)

        accepted = []
        for tick in range(8):
            accepted.append(((frame.q-home)/scale)[sdk]*signs)
            policy.infer.return_value = action * (tick+2)
            frame = controller.observe(*sample, image, "hold", owned=True, speed=.3)
            controller.accept(frame, "hold", decision=True)
        body, depth, angles, context = policy.infer.call_args.args
        self.assertEqual(body.shape, (768,))
        self.assertEqual(depth.shape, (8, 18, 32))
        np.testing.assert_array_equal(body[48:72], 0.)
        np.testing.assert_array_equal(context[2:], [0., 0.])
        np.testing.assert_allclose(angles, q[sdk]*signs)
        np.testing.assert_allclose(body[72:304].reshape(8, 29)[-1], (q-home)[sdk]*signs)
        np.testing.assert_allclose(body[304:536].reshape(8, 29)[-1], dq[sdk]*signs*.05)
        np.testing.assert_allclose(body[536:].reshape(8, 29), accepted, atol=1.e-8, rtol=0)

    @unittest.skipUnless(pc.BUNDLE.is_file(), "B0 bundle is external to the image")
    def test_pinned_cpu_policy_feedback_after_slew(self):
        bundle = pc.bundle(pc.BUNDLE)
        policy = pc.B0(bundle, "cpu")
        controller = pc.StairController(policy)
        hw = json.loads(bundle["after1/hardware.json"])
        # Match by joint name rather than reusing the model loader's permutation.
        slots = [hw["order_physx"].index(name+"_joint") for name in b0_replay.JOINT_NAMES]

        def axis(key):
            return np.array(hw[key])[slots]

        # SDK UserCtrl example pose with a flat synthetic image. No simulated dynamics.
        q = np.array([-.1, 0, 0, .3, -.2, 0]*2 + [0, 0, 0] +
                     [.2, .2, 0, .9, 0, 0, 0] + [.2, -.2, 0, .9, 0, 0, 0])
        sample = q, np.zeros(29), np.zeros(29), np.array([1., 0., 0., 0.]), np.zeros(3)
        image = np.full((18, 32), .8, np.float32)
        for _ in range(pc.HISTORY_CYCLES):
            controller.observe(*sample, image, "hold", owned=False, speed=.3)
        frame = controller.observe(*sample, None, "hold", owned=True, speed=.3)
        np.testing.assert_array_equal(frame.kp, axis("kp_nm_per_rad"))
        np.testing.assert_array_equal(frame.kd, axis("kd_nm_per_rad_s"))
        home, scale = axis("q_default_rad"), axis("action_scale_rad")
        signed = axis("actor_to_physx_sign")
        np.testing.assert_array_equal(policy.neutral, (home*signed)[policy.sdk])
        np.testing.assert_array_equal(policy.scale, scale[policy.sdk])
        predicted = home[policy.sdk] + (scale*signed)[policy.sdk]*policy.prev
        np.testing.assert_allclose(controller.preview, predicted, atol=1.e-12, rtol=0)
        expected = ((frame.q-home)*signed/scale)[policy.sdk]
        self.assertFalse(np.allclose(policy.prev, expected))
        controller.accept(frame, "hold", decision=False)
        controller.observe(*sample, image, "hold", owned=True, speed=.3)
        np.testing.assert_allclose(policy.history[5][-1], expected, atol=1.e-7, rtol=0)
        np.testing.assert_array_equal(policy.history[2], np.zeros((8, 3)))
