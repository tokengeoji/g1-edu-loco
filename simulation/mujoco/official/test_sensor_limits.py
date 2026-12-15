# Author: Codex (IIC)
"""Verify sensor envelopes on the same paths as published and saved frames."""
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g1_sensors import CAMERA_RANGE_M, ELEVATION_DEG, HEIGHT, WIDTH, read_camera, read_lidar, stereo_depth
from g1_sensors import DEPTH_ENCODING, save_frame
from measure_capture import measure
from sensor_module import FrameRequest, FrameServer, MAX_FRAME_AGE_S, address, frame_due, request


class SensorLimitTest(unittest.TestCase):
    def test_range_stereo_overlap_occlusion_and_mm_precision(self):
        left = np.full((2, 60), 1.23456, dtype=np.float32)
        right = left.copy()
        # A 100-pixel focal length gives about four pixels of disparity here.
        right[0, 20] = .5
        right[0, 30] = 3.0
        left[1, 20:24] = [.29999, 3.0001, np.inf, np.nan]
        measured = stereo_depth(left, right, 100, 20)
        self.assertTrue(np.isnan(measured[0, :5]).all())
        self.assertTrue(np.isnan(measured[0, [24, 34]]).all())
        self.assertTrue(np.isnan(measured[1, 20:24]).all())
        self.assertAlmostEqual(measured[1, 30], 1.235, places=6)
        for boundary in CAMERA_RANGE_M:
            plane = np.full((1, 60), boundary, np.float32)
            self.assertAlmostEqual(stereo_depth(plane, plane, 100, 20)[0, 50], boundary, places=6)

    def test_working_scene_exports_profile_and_selected_arrays(self):
        # Synthetic IR depth camera looks along -Z at a plane 1 m away.
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody><camera name="front_rgbd" pos="0 0 1" fovy="58"/>
            <geom type="plane" size="3 3 .1"/></worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            rgb, depth, profile = read_camera(model, data, renderer, stream="depth")
            self.assertIsNone(rgb)
            self.assertEqual(depth.shape, (480, 640))
            self.assertTrue(np.isnan(depth[:, :20]).all())
            np.testing.assert_allclose(depth[:, 23:], 1.)
            self.assertAlmostEqual(profile["fov_deg"][0], 72.9346374)
            rgb, depth, _ = read_camera(model, data, renderer, stream="color")
            self.assertEqual(rgb.shape, (480, 640, 3))
            self.assertIsNone(depth)
            model.camera("front_rgbd").fovy[:] = 90
            with self.assertRaisesRegex(ValueError, "field of view"):
                read_camera(model, data, renderer)

    def test_lidar_removes_self_returns_after_occlusion_and_rejects_near_targets(self):
        def scan(obstacle):
            model = mujoco.MjModel.from_xml_string(f"""
                <mujoco><worldbody><body name="robot"><site name="mid360_link"/>
                <geom type="sphere" size=".01" pos="0 0 -1"/>{obstacle[0]}</body>
                <geom type="box" size=".05 .45 .3" pos="1.5 0 0"/>{obstacle[1]}
                </worldbody></mujoco>""")
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            return read_lidar(model, data)[0]
        free = scan(("", ""))
        occluded = scan(('<geom type="box" size=".02 .12 .12" pos=".45 0 0" group="1"/>', ""))
        near = scan(("", '<geom type="box" size=".01 .10 .10" pos=".15 0 0"/>'))
        row = np.argmin(np.abs(ELEVATION_DEG))
        self.assertEqual(free.shape, (16, 360, 3))
        self.assertTrue(np.isfinite(free[row, 0]).all())
        self.assertTrue(np.isnan(occluded[row, 0]).all())
        self.assertTrue(np.isnan(near[row, 0]).all())

    def test_depth_only_ros_stream_carries_mm_zero_and_same_stamp_in_calibration(self):
        from ros_sensors import CameraPublisher
        from builtin_interfaces.msg import Time
        node = Mock()
        image_pub, info_pub = Mock(), Mock()
        node.create_publisher.side_effect = [image_pub, info_pub]
        pub = CameraPublisher(node, "depth")
        self.assertEqual(list(pub.streams), ["depth"])
        depth = np.array([[np.nan, .35]], dtype=np.float32)
        info = dict(size_px=[2, 1], fx_px=2., fy_px=2., cx_px=.5, cy_px=0.,
                    translation_world_m=[0., 0., .5], rotation_to_world=np.eye(3).tolist())
        stamp = Time(sec=2, nanosec=45)
        transforms = pub.publish({"depth_m": depth}, info, stamp)
        image = image_pub.publish.call_args[0][0]
        self.assertEqual(image.encoding, "16UC1")
        np.testing.assert_array_equal(np.frombuffer(image.data, dtype="<u2"), [0, 350])
        self.assertEqual(image.header.stamp, info_pub.publish.call_args[0][0].header.stamp)
        self.assertEqual(image.header.stamp, transforms[0].header.stamp)

    def test_duplicate_frozen_pose_is_not_publishable_and_age_expires(self):
        self.assertTrue(frame_due(0, None, 30))
        self.assertFalse(frame_due(10, 10, 30))
        self.assertFalse(frame_due(33_333_333, 0, 30))
        self.assertTrue(frame_due(33_333_334, 0, 30))
        self.assertFalse(frame_due(99_999_999, 0, 10))
        with tempfile.TemporaryDirectory() as tmp:
            sample = save_frame(tmp, {"sim_time_s": 1, "camera": {
                "frame": "front_rgbd_optical", "size_px": [10, 10], "fx_px": 5., "fy_px": 5.,
                "cx_px": 4.5, "cy_px": 4.5, "rotation_to_world": np.eye(3).tolist(),
                "translation_world_m": [0., 0., 0.], "depth": DEPTH_ENCODING}},
                depth_m=np.ones((10, 10), np.float32))
            self.assertEqual(measure(sample)["camera_model"], "mujoco_ideal_pinhole")
        session_id = f"limit-test-{time.monotonic_ns()}"
        with FrameServer(address("camera", session_id), FrameRequest) as server:
            server.sensor = "camera"
            server.latest = (dict(camera={}, generation=7, sequence=1, sim_time_s=.5, stamp_ns=500000000,
                                  target_hz=30), {}, time.monotonic() - MAX_FRAME_AGE_S - 1)
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
            worker.start()
            try:
                for action in (b"S", b"F"):
                    with socket.socket(socket.AF_UNIX) as peer:
                        peer.connect(server.server_address)
                        peer.sendall(action)
                        reply = peer.recv(4096)
                        if action == b"S":
                            self.assertFalse(json.loads(reply)["fresh"])
                        else:
                            self.assertEqual(reply, b"")
                meta, arrays, _ = server.latest
                server.latest = meta, arrays, time.monotonic()
                self.assertTrue(request("camera", session_id, b"S", generation=7)["fresh"])
                self.assertFalse(request("camera", session_id, b"S", generation=8)["fresh"])
                with self.assertRaisesRegex(RuntimeError, "재설정"):
                    request("camera", session_id, b"F", generation=8)
            finally:
                server.shutdown()
                worker.join()
