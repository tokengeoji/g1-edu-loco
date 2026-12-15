# Author: Codex (IIC)
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from simulation.isaaclab.stair_reward_audit import audit


class RewardAuditTest(unittest.TestCase):
    def test_unearned_support_cannot_hide_under_flight_reward_cap(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "episodes.npz"
            loads = np.zeros((2, 2, 1, 3))
            loads[:, 0, 0] = [50., 50., 25.]
            # Two consecutive 2ms intervals at 0.5m/s yield 2mm of slide.
            names = ["approach", "support", "platform", "loaded_slip_m", "finish"]
            np.savez(path, physics_foot_surface_load=loads, physics_slot=[0, 0], physics_accepted_tick=[1, 2],
                     action_slot=[0], action_episode_tick=[0], action_accepted_tick=[2], action_command=[[.5, 0., 0.]],
                     action_reward_terms=[[0., .5, 0., -.001, 0.]], physics_ascent_levels=[0, 0],
                     physics_descent_levels=[0, 0], physics_upper_crossed=[False, False])
            with path.open("rb") as f:
                checksum = file_digest(f, "sha256").hexdigest()
            geometry = dict(reward_weights=dict(approach=.25, support=2., platform=.25, loaded_slip_m=-.5, finish=4.),
                            support_max_tangential_speed_m_s=.2, command_start_s=0., speed_m_s=.5,
                            geometry={"step_count": 4})
            lane = dict(slot=0, course="up", rise_m=.2, going_m=.25, outcome="foot_side_collision",
                        accepted_ticks=2, course_geometry=geometry,
                        support=dict(support_threshold_n=30., landing_first_reached_s=None))
            record = dict(dataset=dict(path=path.name, sha256=checksum), lanes=[lane], status="recorded",
                          run_id="audit-test", checkpoint_sha256="0"*64, physics_dt_s=.002, reward_names=names,
                          foot_surface_load_features=["normal_n", "top_normal_n", "top_normal_times_slip_n_m_s"])
            receipt = root / "receipt.json"
            receipt.write_text(json.dumps(record))
            result = audit(receipt)
            self.assertEqual(result["lanes"][0]["findings"], ["unearned_ordered_support"])
            self.assertAlmostEqual(result["max_continuous_fast_slip_m"], .002)
            self.assertAlmostEqual(result["lanes"][0]["longest_fast_slip_s"], .004)
            self.assertEqual(result["completes_without_loaded_overspeed"], 0)
            geometry["command_protocol"] = "operator-clock-v1"
            receipt.write_text(json.dumps(record))
            self.assertIn("unexpected_command_cue", audit(receipt)["lanes"][0]["findings"])
