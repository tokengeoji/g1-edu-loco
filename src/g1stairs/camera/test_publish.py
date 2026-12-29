# Author: Codex (IIC)
import ctypes
import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from . import __main__ as cli, cuda_color, publish, realsense
from .test_realsense import _device, _profile, _sdk


class Message:
    def __init__(self):
        self.header = NS()


def frame(pixels, ms, units=None):
    data = Mock()
    data.get_data.return_value = pixels
    data.get_timestamp.return_value = ms
    data.get_frame_timestamp_domain.return_value = "hardware_clock"
    data.get_frame_number.return_value = 501
    data.get_units.return_value = units
    return data


class LiveCameraTests(unittest.TestCase):
    def test_camera_clock_preserves_sensor_interval_despite_receive_jitter(self):
        clock = publish.FrameStamp()
        f = frame(None, 1250)
        self.assertEqual(clock.nanoseconds(f, 4_000_000_000), 4_000_000_000)
        f.get_timestamp.return_value = 1300
        self.assertEqual(clock.nanoseconds(f, 5_000_000_000), 4_050_000_000)
        f.get_frame_timestamp_domain.return_value = "system_time"
        self.assertEqual(clock.nanoseconds(f, 5_000_000_000), 1_300_000_000)

    def test_z16_converts_native_measurement_to_representable_millimetres(self):
        img = np.array([[0, 2, 8, 65535]], dtype=np.uint16)
        self.assertIs(publish.depth_millimetres(img, np.float32(0.001)), img)
        np.testing.assert_array_equal(publish.depth_millimetres(img, 0.002), [[0, 4, 16, 0]])
        np.testing.assert_array_equal(publish.depth_millimetres(img, 0.00025), [[0, 0, 2, 16384]])
        with self.assertRaisesRegex(realsense.CameraError, "INVALID_DEPTH_SCALE"):
            publish.depth_millimetres(img, float("nan"))

    def setUp(self):
        self.device = _device("Intel RealSense D435i", _profile(2, 1, 30, "color", "yuyv"))
        self.sdk = _sdk(self.device)
        self.sdk.stream.color, self.sdk.format.bgr8, self.sdk.format.yuyv = "color", "bgr8", "yuyv"
        self.pipe = self.sdk.pipeline.return_value
        profile = self.pipe.start.return_value.get_stream.return_value.as_video_stream_profile.return_value
        profile.get_intrinsics.return_value = NS(width=2, height=1, fx=1.5, fy=1.6, ppx=0.5, ppy=0.6,
                                                 coeffs=[0.0]*5, model="none")
        self.color = frame(np.array([[[2, 4, 8], [1, 3, 5]]], dtype=np.uint8), 100)
        self.profile = profile
        self.profile.format.return_value = "format.bgr8"
        self.depth = frame(np.array([[0, 183]], dtype=np.uint16), 101, 0.002)
        self.frames = NS(get_depth_frame=lambda: self.depth, get_color_frame=lambda: self.color)
        self.ros = Mock()
        node = self.ros.create_node.return_value
        node.get_clock.return_value.now.return_value.nanoseconds = 4_000_000_000
        self.sent = {}
        def publisher(_type, topic, _qos):
            self.sent[topic] = []
            pub = Mock()
            pub.publish.side_effect = self.sent[topic].append
            return pub
        node.create_publisher.side_effect = publisher
        self.modules = {"rclpy": self.ros, "rclpy.time": NS(Time=lambda nanoseconds: NS(to_msg=lambda: nanoseconds)),
                        "rclpy.qos": NS(qos_profile_sensor_data="sensor"), "sensor_msgs": Mock(),
                        "sensor_msgs.msg": NS(CameraInfo=Message, Image=Message)}
        self.addCleanup(patch.stopall)
        patch.dict(os.environ).start()
        os.environ.pop("G1_CAMERA_COLOR_BACKEND", None)
        self.cuda = patch.object(cuda_color, "_library",
                                 side_effect=realsense.CameraError("CUDA_UNAVAILABLE: test driver")).start()
        patch.object(realsense, "_sdk", return_value=self.sdk).start()
        patch.dict("sys.modules", self.modules).start()

    def test_start_publishes_matching_image_info_and_closes_device(self):
        self.ros.ok.side_effect = [True, True, False, False]
        self.pipe.try_wait_for_frames.return_value = True, self.frames
        with patch.dict("sys.modules", {"cv2": None}), redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["start", "--width", "2", "--height", "1"]), 0)
        self.sdk.config.return_value.enable_stream.assert_any_call("color", 2, 1, "bgr8", 30)
        self.cuda.assert_not_called()
        self.pipe.stop.assert_called_once()
        self.ros.create_node.return_value.destroy_node.assert_called_once()
        for kind, topic, encoding, expected in [
            ("color", "image_raw", "bgr8", [2, 4, 8, 1, 3, 5]),
            ("depth", "image_rect_raw", "16UC1", list(np.array([0, 366], dtype=np.uint16).tobytes())),
        ]:
            # RealSense may repeat a previous frame in a synchronized frameset.
            image, = self.sent[f"/g1/head/{kind}/{topic}"]
            info, = self.sent[f"/g1/head/{kind}/camera_info"]
            self.assertEqual((image.header.frame_id, image.header.stamp),
                             (info.header.frame_id, info.header.stamp))
            self.assertEqual(image.encoding, encoding)
            self.assertEqual(list(image.data), expected)
            self.assertEqual((info.k[0], info.k[4], info.p[2]), (1.5, 1.6, 0.5))
        self.assertEqual(self.sdk.config.return_value.enable_stream.call_count, 2)
        self.sdk.config.return_value.enable_device.assert_called_once_with("mock-Intel RealSense D435i")

    def test_native_yuyv_publishes_bgr8_without_sdk_color_conversion(self):
        try:
            import cv2
        except (ImportError, OSError):
            self.skipTest("OpenCV unavailable")
        self.ros.ok.side_effect = [True, False, False]
        self.pipe.try_wait_for_frames.return_value = True, self.frames
        self.profile.format.return_value = "format.yuyv"
        packed = np.array([81, 90, 145, 240], dtype=np.uint8).reshape(1, 2, 2)
        self.color.get_data.return_value = packed.view(np.uint16).reshape(1, 2)
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["start", "--width", "2", "--height", "1"]), 0)
        self.assertIn("backend: cpu", out.getvalue())
        self.cuda.assert_not_called()
        self.sdk.config.return_value.enable_stream.assert_any_call("color", 2, 1, "yuyv", 30)
        image, = self.sent["/g1/head/color/image_raw"]
        self.assertEqual((image.encoding, image.step), ("bgr8", 6))
        self.assertEqual(list(image.data), [0, 0, 254, 73, 74, 255])
        cpu = lambda data: cv2.cvtColor(data, cv2.COLOR_YUV2BGR_YUY2)
        self.assertEqual(publish._yuyv_to_bgr(packed, 1, 2, cpu).tobytes(), bytes(image.data))
        with self.assertRaisesRegex(realsense.CameraError, "COLOR_FORMAT_MISMATCH"):
            publish._yuyv_to_bgr(packed[:, :, 0], 1, 2, cpu)

    def test_nonmatching_yuyv_profile_keeps_sdk_bgr8(self):
        args = NS(width=2, height=1, fps=60, color_backend="cpu")
        self.assertEqual(publish._color_format(self.sdk, self.device, args), "bgr8")
        args.color_backend = "cuda"
        with self.assertRaisesRegex(realsense.CameraError, "COLOR_PROFILE_UNSUPPORTED"):
            publish._color_format(self.sdk, self.device, args)

    def test_requested_cuda_fails_before_opening_device(self):
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(["start", "--color-backend", "cuda"]), 1)
        self.assertIn("CUDA_UNAVAILABLE", err.getvalue())
        self.pipe.start.assert_not_called()

    def test_cpu_overrides_gpu_image_without_initializing_cuda(self):
        os.environ["G1_CAMERA_COLOR_BACKEND"] = "cuda"
        self.ros.ok.return_value = False
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["start", "--color-backend", "cpu"]), 0)
        self.cuda.assert_not_called()

    def test_invalid_image_setting_fails_before_opening_device(self):
        os.environ["G1_CAMERA_COLOR_BACKEND"] = "unknown"
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(["start"]), 1)
        self.assertIn("INVALID_COLOR_BACKEND", err.getvalue())
        self.cuda.assert_not_called()
        self.pipe.start.assert_not_called()

    def test_cuda_verifies_device_converts_color_and_releases_buffers(self):
        os.environ["G1_CAMERA_COLOR_BACKEND"] = "cuda"
        self.cuda.side_effect = None
        lib = self.cuda.return_value
        lib.yuyv_alloc.return_value = None
        def convert(_storage, src, dst, pixels):
            if pixels == 6:
                expected = bytes([0, 0, 0, 255, 255, 255, 0, 0, 254, 73, 74, 255, 255, 0, 0, 255, 197, 197])
            else:
                self.assertEqual(ctypes.string_at(src, 2 * pixels), bytes([16, 128, 235, 128]))
                expected = bytes([0, 0, 0, 255, 255, 255])
            ctypes.memmove(dst, expected, len(expected))
        lib.yuyv_convert.side_effect = convert
        self.profile.format.return_value = "format.yuyv"
        self.color.get_data.return_value = np.array([16, 128, 235, 128], np.uint8).reshape(1, 2, 2)
        self.ros.ok.side_effect = [True, False, False]
        self.pipe.try_wait_for_frames.return_value = True, self.frames
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["start", "--width", "2", "--height", "1"]), 0)
        self.assertIn("backend: cuda", out.getvalue())
        self.assertEqual(lib.yuyv_convert.call_count, 2)
        lib.yuyv_free.assert_called_once()
        image, = self.sent["/g1/head/color/image_raw"]
        self.assertEqual(list(image.data), [0, 0, 0, 255, 255, 255])
        depth, = self.sent["/g1/head/depth/image_rect_raw"]
        self.assertEqual(depth.encoding, "16UC1")

    def test_failed_cuda_self_test_releases_buffers(self):
        self.cuda.side_effect = None
        lib = self.cuda.return_value
        lib.yuyv_alloc.return_value = None
        lib.yuyv_convert.return_value = b"kernel launch failed"
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main(["start", "--color-backend", "cuda"]), 1)
        self.assertIn("CUDA_CONVERSION_FAILED", err.getvalue())
        lib.yuyv_free.assert_called_once()
        self.pipe.start.assert_not_called()

    def test_missing_frames_and_interrupt_both_release_the_camera(self):
        self.ros.ok.return_value = True
        args = NS(stream="depth", width=2, height=1, fps=15, device_index=None, timeout_s=1)
        self.pipe.try_wait_for_frames.return_value = False, None
        with patch.object(publish.time, "monotonic", side_effect=[0.0, 1.2]):
            with self.assertRaisesRegex(realsense.CameraError, "NO_CAMERA_FRAMES"):
                publish.start(args)
        self.pipe.try_wait_for_frames.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            publish.start(args)
        self.assertEqual(self.pipe.stop.call_count, 2)
        self.assertEqual(self.ros.shutdown.call_count, 2)
        self.cuda.assert_not_called()
        self.assertEqual(self.sdk.config.return_value.enable_stream.call_args.args, ("depth", 2, 1, "z16", 15))
