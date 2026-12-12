"""Check physical terminal provenance for the landing-speed A/B event reader."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from simulation.isaaclab.stair_contact_motion import MATERIAL, RULE_IDS
from simulation.isaaclab.stair_landing_speed_trial import touchdown_events


class LandingSpeedTerminalTests(unittest.TestCase):
    def test_physical_incomplete_descent_and_rejected_incomplete_streams(self):
        cause = "incomplete_descent"
        with TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root/"trajectory.npz"
            np.savez(raw, action_slot=[0], action_terminal_cause=[cause], action_accepted_tick=[2],
                     physics_slot=[0, 0], physics_foot_surface_load=np.zeros((2, 2, 1, 3)),
                     physics_foot_pose=np.zeros((2, 2, 7)), physics_foot_vel=np.zeros((2, 2, 6)),
                     contact_slot=np.empty(0, dtype=int), contact_points=np.empty((0, 8)),
                     contact_sensor_id=np.empty(0, dtype=int), contact_accepted_tick=np.empty(0, dtype=int))
            lane = dict(slot=0, outcome=cause, policy_steps=1, accepted_ticks=2,
                        support=dict(slip_rule_id=RULE_IDS[MATERIAL], outcome=cause,
                                     accepted_steps=2, support_threshold_n=35.),
                        initial_state=dict(foot_pose=np.zeros((2,7)).tolist(), foot_vel=np.zeros((2,6)).tolist()))
            receipt = root/"receipt.json"
            def write(row):
                receipt.write_text(json.dumps(dict(status="recorded", archive_kind="all_started_episodes",
                     dataset=dict(path=raw.name, sha256=sha256(raw.read_bytes()).hexdigest()), lanes=[row])))
            write(lane)
            self.assertEqual(touchdown_events(receipt), [])
            for difference in (dict(outcome="collector_cut"), dict(accepted_ticks=1),
                               dict(policy_steps=2), dict(outcome="complete")):
                with self.subTest(difference=difference):
                    write(dict(lane, **difference))
                    with self.assertRaisesRegex(ValueError, "fully terminated"):
                        touchdown_events(receipt)
