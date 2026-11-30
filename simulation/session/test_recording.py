# Author: Codex (IIC)
"""Check recorded command readback, body-frame travel and separation of reset/hold segments."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from simulation.session.recording import Recorder


class ExampleWorld:
    def __init__(self):
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=.002))
        yaw = math.pi / 2
        self.state = {
            "mode": "walk", "fsm_id": 501, "standing_hold": False, "braking_to_stand": False, "paused": False,
            "controller_backend": "unitree_rl_gym_12dof", "idle_controller": "policy", "pose_constrained": False,
            "terrain": "flat", "course": {"terrain": "flat"}, "pose_epoch": 1, "sim_time_s": 0.,
            "base_position_m": [1., 2., .78], "base_orientation_wxyz": [math.cos(yaw/2), 0., 0., math.sin(yaw/2)],
            "base_velocity_world_m_s": [-.1, .25, 0.], "base_angular_velocity_world_rad_s": [0., 0., 0.],
            "command": [0., 0., 0.], "applied_command": [0., 0., 0.],
        }

    def status(self):
        return self.state


class TestRecorder(unittest.TestCase):
    def test_trajectory_and_zero_command_drift_exclude_resets_and_constrained_poses(self):
        world = ExampleWorld()
        with tempfile.TemporaryDirectory() as root:
            log = Recorder(root)
            directory = Path(log.start("motion", world)["directory"])
            self.assertFalse(json.loads((directory / "metadata.json").read_text())["complete"])
            world.state.update(sim_time_s=1., base_position_m=[.9, 2.25, .78])
            log.sample(world)
            world.state.update(pose_epoch=2, sim_time_s=0., base_position_m=[100., -100., 5.],
                               mode="scene", pose_constrained=True, paused=True, standing_hold=True)
            log.sample(world)
            world.state.update(sim_time_s=1., base_position_m=[101., -100., 5.])
            log.sample(world)
            log.stop(world)
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(len(summary["segments"]), 2)
            walk, scene = summary["segments"]
            self.assertAlmostEqual(walk["measured_forward_m"], .25)
            self.assertAlmostEqual(walk["measured_left_m"], .1)
            self.assertAlmostEqual(walk["zero_command_mean_planar_speed_m_s"], math.hypot(.25, .1))
            self.assertEqual(scene["zero_command_sim_s"], 0.)
            self.assertIsNone(scene["zero_command_mean_planar_speed_m_s"])
            self.assertAlmostEqual(summary["in_segment_planar_path_m"], math.hypot(.25, .1) + 1)
            with (directory / "trajectory.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["segment"] for r in rows], ["0", "0", "1", "1"])
            self.assertAlmostEqual(float(rows[0]["forward_m_s"]), .25)
            self.assertAlmostEqual(float(rows[0]["left_m_s"]), .1)
            self.assertTrue(json.loads((directory / "metadata.json").read_text())["complete"])
            with self.assertRaises(FileExistsError):
                log.start("motion", world)

    def test_command_events_link_request_and_readback_without_recording_polls(self):
        world = ExampleWorld()
        with tempfile.TemporaryDirectory() as root:
            log = Recorder(root)
            path = Path(log.start("keys", world)["directory"])
            with self.assertRaises(ValueError):
                log.start("duplicate", world)
            for request in ({"command": "status"}, {"command": "health"}, {"command": "record", "action": "status"}):
                log.event(request, {}, world)
            log.event({"command": "key", "key": "8"}, {"key_outcome": "pending"}, world, received_ns=123)
            world.state["fsm_id"] = 802
            log.event({"command": "key", "key": "\r"}, {"fsm_id": 802, "key_outcome": "confirmed"}, world)
            log.event({"command": "move", "vx": 100}, None, world, error="out of range")
            log.event({"command": "key", "key": "?"}, {"message": "stop before help"}, world)
            ack = log.stop(world, reason="session_closed")
            self.assertFalse(log.active)
            self.assertEqual(ack["event_count"], 4)
            self.assertNotIn("segments", ack)
            events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
            self.assertEqual(events[0]["received_monotonic_ns"], 123)
            self.assertEqual(events[1]["request"]["key"], "\r")
            self.assertEqual(events[1]["result"]["key_outcome"], "confirmed")
            self.assertLess(events[1]["before_sample"], events[1]["after_sample"])
            self.assertFalse(events[2]["rpc_ok"])
            self.assertEqual(events[2]["error"], "out of range")
            self.assertEqual(events[3]["request"]["key"], "?")

    def test_signed_turn_and_command_are_measured_independently(self):
        world = ExampleWorld()
        def quaternion(yaw):
            return [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
        world.state["base_orientation_wxyz"] = quaternion(math.radians(179))
        with tempfile.TemporaryDirectory() as root:
            log = Recorder(root)
            path = Path(log.start("turn", world)["directory"])
            world.state.update(sim_time_s=2., base_orientation_wxyz=quaternion(math.radians(-177)),
                               command=[0., 0., 0.], applied_command=[.3, -.1, .4])
            log.sample(world)
            log.stop(world)
            segment = json.loads((path / "summary.json").read_text())["segments"][0]
            self.assertEqual(segment["integrated_applied_command"], [.6, -.2, .8])
            self.assertAlmostEqual(segment["measured_yaw_rad"], math.radians(4))
            self.assertEqual(segment["zero_command_sim_s"], 0.)


if __name__ == "__main__":
    unittest.main()
