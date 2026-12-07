# Author: Codex (IIC)
"""Check the named PC2 capture/analysis workflow and simulated telemetry provenance."""
from contextlib import redirect_stdout
import io
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from g1stairs.camera.__main__ import main as camera
from g1stairs.geometry.__main__ import main as geometry
from g1stairs.monitoring.telemetry import serialize
from g1stairs.session import read_json, read_jsonl
from simulation.mujoco.official import operator_commands


class OperatorCommandsTest(unittest.TestCase):
    def test_named_depth_run_uses_each_frames_own_pose(self):
        # With the camera looking straight down, one metre depth yields surfaces
        # at world z=0.15 and z=0.30 from the two different sensor heights.
        intr = dict(width=48, height=48, fx=40., fy=40., cx=23.5, cy=23.5,
                    distortion="none", coefficients=[0.] * 5)
        info = dict(frame="front_rgbd_optical", model="mujoco_rectified_stereo")
        def inputs(_):
            for i, height in enumerate((1.15, 1.30)):
                pose = dict(source_frame=info["frame"], frame_id="world", ground_z_m=0.,
                            rotation=np.diag([1, -1, -1]).tolist(), translation_m=[0., 0., height])
                yield info, intr, dict(frame_number=i + 1, host_rx_monotonic_ns=2*i + 1,
                                       calibration=pose), np.full((48, 48), 1000, dtype=np.uint16)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            args = ["--runs-dir", tmp, "--run", "stairs-01"]
            with patch.object(operator_commands, "depth_frames", side_effect=inputs):
                operator_commands.main(["camera", "record", *args])
            self.assertEqual(camera(["replay", *args]), 0)
            self.assertEqual(geometry(["measure", "--all-frames", *args]), 0)
            self.assertEqual(geometry(["view", "--map", *args]), 0)
            root = Path(tmp, "stairs-01")
            self.assertEqual(read_json(root / "depth/manifest.json")["source"], "mujoco")
            self.assertEqual(read_json(root / "geometry/manifest.json")["calibration_scope"], "per_frame")
            frames = list(read_jsonl(root / "geometry/stairs.jsonl"))
            np.testing.assert_allclose([s["treads"][0]["z_m"] for s in frames], [.15, .30])
            with self.assertRaises(FileExistsError):
                operator_commands.main(["camera", "record", *args])

    def test_reset_during_capture_cannot_publish_a_partial_run(self):
        info = dict(frame="front_rgbd_optical", model="mujoco_rectified_stereo",
                    size_px=[2, 2], fx_px=2., fy_px=2., cx_px=.5, cy_px=.5,
                    rotation_to_world=np.eye(3).tolist(), translation_world_m=[0., 0., 0.])
        metadata = dict(stamp_ns=123456, sequence=1, sim_time_s=.2, camera=info)
        first = {"model": "world", "generation": 1}
        reset = {"model": "world", "generation": 2}
        poses = iter((first, first, reset))
        def read_frame(sensor, model, action, generation):
            self.assertEqual(generation, 1)
            return metadata, {"depth_m": np.ones((2, 2))}
        modules = {"g1_walk": SimpleNamespace(client=lambda _: next(poses)),
                   "sensor_module": SimpleNamespace(CAMERA_RATE_HZ=30, request=read_frame)}
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            args = ["camera", "record", "--runs-dir", tmp, "--run", "reset", "--seconds", "2"]
            with self.assertRaisesRegex(ValueError, "초기화"):
                operator_commands.main(args)
            self.assertFalse((Path(tmp) / "reset/depth").exists())

    def test_unmodeled_health_channels_do_not_display_dds_defaults(self):
        motor = SimpleNamespace(q=0.2, dq=0.3, tau_est=4., temperature=[0, 0], motorstate=0)
        imu = SimpleNamespace(quaternion=[1, 0, 0, 0], gyroscope=[0]*3, accelerometer=[0]*3,
                              rpy=[0]*3, temperature=0)
        msg = SimpleNamespace(mode_pr=0, mode_machine=5, imu_state=imu, motor_state=[motor]*29, tick=1500)
        sample = serialize(msg, 1, simulated=True)
        joint = sample["joints"][0]
        self.assertIsNone(joint["temperature_casing_c"])
        self.assertIsNone(joint["temperature_winding_c"])
        self.assertIsNone(sample["imu"]["temperature_c"])
        self.assertIsNone(sample["bms"])
        self.assertIsNone(sample["motor_bus_voltage_v"])
        self.assertEqual(joint["sim_actuator_torque_nm"], 4.)
        self.assertEqual(sample["sim_time_s"], 1.5)
