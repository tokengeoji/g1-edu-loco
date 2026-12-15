# Author: Codex (IIC)
"""Independent checks of the additional downhill lip impulse used in the PPO comparison."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from simulation.isaaclab.stair_contacts import FOOT_NAMES
from simulation.isaaclab.stair_departure_lip_reward import analyze_departure_impulses, departure_lip_points, rear_departure_witness
from simulation.isaaclab.stair_episode_archive import file_sha256


class DepartureLipRewardTest(unittest.TestCase):
    def test_rear_face_cost_uses_the_striking_link_frame(self):
        # With a half turn in yaw, a point forward in world x is behind in foot x.
        poses = np.array([[0., 0., .6, 1., 0., 0., 0.], [.80, 4., .59, 0., 0., 0., 1.]])
        contact = dict(link=FOOT_NAMES[1], surface="iic_upper_approach",
                       point_w=[.85, 4., .59], normal_w=[1., 0., 0.])
        lane = dict(course="down", outcome="foot_side_collision", support={"forbidden_contact": contact},
                    course_geometry={"geometry": {"start_x_m": .85}})
        result = rear_departure_witness(lane, poses)
        self.assertTrue(result["rear"])
        np.testing.assert_allclose(result["foot_local_contact_m"], [-.05, 0., 0.])
        poses[1, 3:] = [1., 0., 0., 0.]
        self.assertFalse(rear_departure_witness(lane, poses)["rear"])
        for normal in ([0., 0., 1.], [0., 1., 0.]):
            contact["normal_w"] = normal
            self.assertIsNone(rear_departure_witness(lane, poses))

    def test_only_departure_face_adds_to_the_original_tread_cost(self):
        surfaces = ["iic_upper_approach", "iic_tread_1"]
        points = np.array([
            [100, .85, 0, .2, 0, 0, 1, 0],   # top supporting contact
            [120, .85, 0, .2, 1, 0, 0, 0],   # leading sole on the lip
            [30, .85, 0, .2, 1, 0, 0, 0],    # opposite sole, same tick
            [40, .85, 0, .2, 1, 0, 0, 0],    # nonfoot
            [50, .85, .65, .2, 0, 1, 0, 0],  # lateral edge of the platform
            [60, .80, 0, .2, 1, 0, 0, 0],    # outside departing edge window
            [70, .85, 0, .2, 1, 0, 0, 0],    # already included tread-side cost
        ], dtype=np.float32)
        ticks = np.array([1, 2, 2, 2, 2, 2, 2])
        sensors = np.array([0, 0, 1, 2, 0, 0, 1])
        sids = np.array([0, 0, 0, 0, 0, 0, 1])
        for kind in ("up", "continuous"):
            self.assertFalse(departure_lip_points(kind, .85, surfaces, sensors, sids, points).any())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root / "data.npz"
            loads = np.zeros((2, 2, 2, 3), dtype=np.float32)
            loads[0, 0, 0] = (100, 100, 0)
            loads[1, 0, 0, 0] = 230
            loads[1, 1, :, 0] = (30, 70)
            arrays = dict(contact_slot=np.zeros(len(points), dtype=int), contact_accepted_tick=ticks,
                          contact_sensor_id=sensors, contact_surface_id=sids, contact_points=points,
                          physics_slot=np.zeros(2, dtype=int), physics_accepted_tick=np.array([1, 2]),
                          physics_foot_surface_load=loads, action_slot=np.array([0]), action_episode_tick=np.array([0]),
                          action_accepted_tick=np.array([2]), action_reward_terms=np.array([[-.25 * .002 * 70 / 100]]),
                          action_reward_term_present=np.ones((1, 1), dtype=bool))
            lane = dict(slot=0, course="down", rise_m=.2, outcome="foot_side_collision", accepted_ticks=2,
                        course_geometry=dict(reward_weights=dict(side_impulse_bws=-.25), foot_top_min_normal_z=.95,
                                             geometry=dict(start_x_m=.85, going_m=.26)), support=dict(support_threshold_n=10.))
            receipt = root / "receipt.json"
            metadata = dict(status="recorded", physics_dt_s=.002, terrain_sensor_links=FOOT_NAMES,
                            reward_names=["side_impulse_bws"], surface_names=surfaces, checkpoint_sha256="test", lanes=[lane])
            def write():
                np.savez(raw, **arrays)
                receipt.write_text(json.dumps(dict(metadata, dataset=dict(path=raw.name, sha256=file_sha256(raw)))))
            write()
            result = analyze_departure_impulses(receipt)
            row = result["lanes"][0]
            self.assertEqual(row["going_m"], .26)
            self.assertEqual((row["credit_tick"], row["contact_points"], row["normal_n"]), (2, 2, 150))
            self.assertAlmostEqual(row["reward_delta"], -.25 * .002 * 150 / 100)
            self.assertAlmostEqual(row["original_action_cost"], -.25 * .002 * 70 / 100)
            lane["going_m"] = .25
            write()
            with self.assertRaisesRegex(ValueError, "tread depth"):
                analyze_departure_impulses(receipt)
            lane["going_m"] = .26
            arrays["action_reward_terms"][:] = row["reward_delta"] + row["original_action_cost"]
            write()
            with self.assertRaises(AssertionError):
                analyze_departure_impulses(receipt)
