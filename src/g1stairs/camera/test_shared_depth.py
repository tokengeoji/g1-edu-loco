# Author: Codex (IIC)
"""Loop back native SDK fixtures over a private temporary Unix socket."""
from pathlib import Path
import socket
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import keepalive, realsense, shared_depth
from .test_realsense import _profile


class SharedDepthTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "depth.sock"
        for guard in (patch.object(shared_depth, "SOCKET_PATH", self.path),
                      patch.object(keepalive, "RUNTIME", Path(directory.name)),
                      patch.object(realsense, "_sdk", side_effect=AssertionError("unexpected USB open"))):
            guard.start()
            self.addCleanup(guard.stop)
        profile = _profile(*realsense.G1_DEPTH_PROFILE)
        profile.get_intrinsics.return_value = SimpleNamespace(
            width=640, height=480, fx=350., fy=349., ppx=318., ppy=241.,
            model="distortion.brown_conrady", coeffs=[0.] * 5)
        self.meta = realsense.depth_metadata("Intel RealSense D435i", profile)
        self.frame = Mock()
        self.frame.get_units.return_value = .00025
        self.frame.get_frame_timestamp_domain.return_value = "timestamp_domain.hardware_clock"

    def publish(self, server, number, age_ns=0):
        pixels = np.full((480, 640), number, dtype=np.uint16)
        self.frame.get_frame_number.return_value = number
        self.frame.get_timestamp.return_value = 1000. + number * 16.7
        self.frame.get_data.return_value = pixels
        image, sample = realsense.frame_sample(self.frame, time.monotonic_ns() - age_ns, self.meta)
        server.publish(image, sample, self.meta)
        pixels.fill(0)  # SDK buffers are reusable after publish returns.
        return sample

    def test_preserves_native_units_calibration_and_sensor_timestamps(self):
        received = []
        state = {"frame_id": "camera_depth_optical"}
        with shared_depth.DepthServer() as server:
            expected = [self.publish(server, 7)]

            def consume(image, sample):
                self.assertEqual(state["depth_source"], "shared_z16")
                self.assertEqual(state["depth_scale_m"], .00025)
                self.assertEqual(state["intrinsics"]["cx"], 318.)
                self.assertEqual(image.dtype, np.uint16)
                np.testing.assert_array_equal(image, sample["frame_number"])
                received.append(sample)
                if len(received) == 2:
                    raise InterruptedError("done")
                self.publish(server, 8)
                expected.append(self.publish(server, 9))

            with self.assertRaisesRegex(InterruptedError, "done"):
                realsense.record(None, 640, 480, 60, None, consume, state)
        self.assertEqual(received, expected)
        self.assertEqual(state["frame_id"], "camera_depth_optical")
        self.assertEqual(state["intrinsics"], self.meta["intrinsics"])
        self.assertFalse(self.path.exists())

    def test_stalled_client_does_not_block_others_or_duplicate_frames(self):
        state = {}
        with socket.socket(socket.AF_UNIX) as stalled, shared_depth.DepthServer() as server:
            self.publish(server, 1)
            stalled.settimeout(1.)
            stalled.connect(str(self.path))
            stalled.sendall(b"D")
            self.assertTrue(stalled.recv(1))
            latest = self.publish(server, 2)
            callback = Mock()
            realsense.record(.12, 640, 480, 60, None, callback, state)
            callback.assert_called_once()
            self.assertEqual(callback.call_args.args[1], latest)
            self.assertEqual(state["requested_seconds"], .12)
            self.assertEqual(state["empty_polls"], 1)

    def test_rejects_stale_frames_and_unsupported_profiles(self):
        with shared_depth.DepthServer() as server:
            self.publish(server, 1, age_ns=2_000_000_000)
            with self.assertRaisesRegex(realsense.CameraError, "NO_DEPTH_FRAMES"):
                realsense.record(.05, 640, 480, 60, None, Mock(), {})
            for fps, index in ((30, None), (60, 0)):
                with self.assertRaisesRegex(realsense.CameraError, "DEVICE_BUSY"):
                    realsense.record(.05, 640, 480, fps, index, Mock(), {})

    def test_scale_changes_fail_before_delivery(self):
        with shared_depth.DepthServer() as server:
            self.publish(server, 1)
            self.frame.get_units.return_value = .001
            with self.assertRaisesRegex(realsense.CameraError, "DEPTH_SCALE_CHANGED"):
                self.publish(server, 2)

    def test_recovers_stale_socket_but_never_replaces_a_live_server_or_file(self):
        with socket.socket(socket.AF_UNIX) as stale:
            stale.bind(str(self.path))
        with shared_depth.DepthServer():
            identity = self.path.stat().st_ino
            with self.assertRaisesRegex(realsense.CameraError, "DEVICE_BUSY"), shared_depth.DepthServer():
                self.fail("a second publisher started")
            self.assertEqual(self.path.stat().st_ino, identity)
        self.path.write_text("existing file")
        with self.assertRaises(realsense.CameraError), shared_depth.DepthServer():
            self.fail("a non-socket was replaced")
        self.assertEqual(self.path.read_text(), "existing file")

    def test_service_recovery_never_falls_through_to_direct_sdk(self):
        with patch.object(keepalive, "active", return_value=True):
            with self.assertRaisesRegex(realsense.CameraError, "g1 camera status"):
                realsense.record(None, 640, 480, 60, None, Mock(), {})
        self.assertFalse(shared_depth.record_if_available(None, realsense.G1_DEPTH_PROFILE, None, Mock(), {}))
