# Author: Codex (IIC)
"""Publish the stock D435i's native optical streams using librealsense and ROS 2."""

from array import array
from contextlib import contextmanager, ExitStack
import math
import sys
import time

import numpy as np

from . import realsense
from .realsense import CameraError


CAMERA_ROOT = "/g1/head"
FRONT_TOPIC = "/g1/unitree_front/color/image_raw"
IMAGE_NAMES = {"color": "image_raw", "depth": "image_rect_raw"}


def depth_millimetres(raw, units):
    """Convert Z16 ticks to REP 118 millimetres. Zero marks unrepresentable ranges."""
    if not math.isfinite(units) or units <= 0:
        raise CameraError("INVALID_DEPTH_SCALE: librealsense returned invalid metres per tick")
    if math.isclose(units, 0.001, rel_tol=1e-7):
        return raw
    mm = np.rint(raw.astype(np.float64) * (units * 1000.0))
    mm[mm > 65535] = 0
    return mm.astype(np.uint16)


def camera_info(profile, frame_id, message_type):
    intr = profile.get_intrinsics()
    info = message_type()
    info.header.frame_id = frame_id
    info.width, info.height = intr.width, intr.height
    fx, fy, cx, cy = intr.fx, intr.fy, intr.ppx, intr.ppy
    if (not all(math.isfinite(v) for v in (fx, fy, cx, cy, *intr.coeffs))
            or min(fx, fy) <= 0):
        raise CameraError("INVALID_CAMERA_INFO: invalid factory intrinsics for active profile")
    # Same CameraInfo projection and distortion conventions as realsense-ros.
    info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    fisheye = realsense._enum_name(intr.model) == "kannala_brandt4"
    info.distortion_model = "equidistant" if fisheye else "plumb_bob"
    info.d = list(intr.coeffs[:4 if fisheye else 5])
    return info


class FrameStamp:
    """Map each optical sensor's hardware clock to ROS time once per session."""

    def __init__(self):
        self.offset_ns = None
        self.last_ns = None

    def nanoseconds(self, frame, received_ns):
        ms = frame.get_timestamp()
        if not math.isfinite(ms) or ms < 0:
            raise CameraError("INVALID_FRAME_TIME: camera returned an invalid acquisition time")
        device_ns = round(ms * 1_000_000)
        domain = realsense._enum_name(frame.get_frame_timestamp_domain())
        if domain in ("global_time", "system_time"):
            return device_ns
        if domain != "hardware_clock":
            raise CameraError(f"INVALID_FRAME_TIME: unsupported clock {domain}")
        if self.offset_ns is None or device_ns < self.last_ns:
            self.offset_ns = received_ns - device_ns
        self.last_ns = device_ns
        return self.offset_ns + device_ns


def _color_backend(args, stack):
    if args.color_backend == "cuda":
        from . import cuda_color
        return "cuda", stack.enter_context(cuda_color.converter(args.width, args.height))
    if args.color_backend != "cpu":
        raise CameraError("INVALID_COLOR_BACKEND: G1_CAMERA_COLOR_BACKEND must be cpu or cuda")
    try:
        import cv2
    except (ImportError, OSError):
        return "sdk", None
    return "cpu", lambda packed: cv2.cvtColor(packed, cv2.COLOR_YUV2BGR_YUY2)


def _yuyv_rates(rs, device, width, height):
    for sensor in device.query_sensors():
        for stream in sensor.get_stream_profiles():
            if stream.stream_type() != rs.stream.color or stream.format() != rs.format.yuyv:
                continue
            video = stream.as_video_stream_profile()
            if (video.width(), video.height()) == (width, height):
                yield video.fps()


def _color_format(rs, device, args):
    # Avoid the SDK's implicit CUDA conversion on CPU-only Jetson containers.
    if args.fps in _yuyv_rates(rs, device, args.width, args.height):
        return rs.format.yuyv
    if args.color_backend == "cuda":
        raise CameraError("COLOR_PROFILE_UNSUPPORTED: requested backend needs a native YUYV profile")
    return rs.format.bgr8


def _yuyv_to_bgr(pixels, height, width, convert):
    # pyrealsense2 exposes the same packed bytes as uint16 or a pair of uint8.
    if pixels.shape == (height, width) and pixels.dtype == np.uint16:
        pixels = pixels.view(np.uint8).reshape(height, width, 2)
    if width % 2 or pixels.shape != (height, width, 2) or pixels.dtype != np.uint8:
        raise CameraError("COLOR_FORMAT_MISMATCH: expected a packed YUYV frame")
    return convert(pixels)


def _ros_pixels(kind, frame, info, convert):
    pixels = np.asanyarray(frame.get_data())
    if kind == "depth":
        if pixels.shape != (info.height, info.width) or pixels.dtype != np.uint16:
            raise CameraError("DEPTH_FORMAT_MISMATCH: expected a native Z16 frame")
        return depth_millimetres(pixels, frame.get_units())
    if convert is not None:
        pixels = _yuyv_to_bgr(pixels, info.height, info.width, convert)
    if pixels.shape != (info.height, info.width, 3) or pixels.dtype != np.uint8:
        raise CameraError("COLOR_FORMAT_MISMATCH: expected a BGR8 frame")
    return pixels


def _ros_image(kind, pixels, info, stamp, message_type):
    msg = message_type()
    msg.header.frame_id = info.header.frame_id
    msg.header.stamp = stamp
    msg.encoding = "16UC1" if kind == "depth" else "bgr8"
    msg.width, msg.height = info.width, info.height
    msg.is_bigendian = int(pixels.dtype.itemsize > 1 and sys.byteorder == "big")
    msg.step = info.width * (2 if kind == "depth" else 3)
    msg.data = array("B", pixels.tobytes(order="C"))
    return msg


def image_message(kind, frame, info, stamp, message_type, convert=None):
    pixels = _ros_pixels(kind, frame, info, convert)
    return _ros_image(kind, pixels, info, stamp, message_type)


def _configure_shared(rs, device, config, args, backend):
    width, height, depth_fps = realsense.G1_DEPTH_PROFILE
    if (args.width, args.height) != (width, height) or backend == "sdk":
        raise CameraError("INVALID_SHARED_PROFILE: expected 640x480 with native YUYV conversion")
    if realsense.G1_DEPTH_PROFILE not in realsense._depth_profiles(rs, device):
        raise CameraError("DEPTH_PROFILE_UNSUPPORTED: expected 640x480 Z16 at 60 Hz")
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, depth_fps)
    if args.stream == "depth":
        return None
    rates = {30, 60}.intersection(_yuyv_rates(rs, device, width, height))
    if not rates:
        raise CameraError("COLOR_PROFILE_UNSUPPORTED: expected 640x480 YUYV at 60 or 30 Hz")
    color_fps = max(rates)
    config.enable_stream(rs.stream.color, width, height, rs.format.yuyv, color_fps)
    return width, height, color_fps, rs.format.yuyv


@contextmanager
def open_camera(args, kinds, backend="cpu", *, shared=False):
    rs = realsense._sdk()
    try:
        context = rs.context()
        config = rs.config()
        device, model = realsense._select_device(rs, context, config, args.device_index)
        if shared:
            requested_color = _configure_shared(rs, device, config, args, backend)
        else:
            for kind in kinds:
                if kind == "depth":
                    fmt = rs.format.z16
                else:
                    fmt = rs.format.bgr8 if backend == "sdk" else _color_format(rs, device, args)
                config.enable_stream(getattr(rs.stream, kind), args.width, args.height, fmt, args.fps)
        pipeline = rs.pipeline(context)
        profile = pipeline.start(config)
    except CameraError:
        raise
    except RuntimeError as exc:
        raise realsense._classify(exc, "STREAM_OPEN_FAILED") from exc
    try:
        profiles = {k: profile.get_stream(getattr(rs.stream, k)).as_video_stream_profile() for k in kinds}
        if shared and requested_color is not None:
            color = profiles["color"]
            if (color.width(), color.height(), color.fps(), color.format()) != requested_color:
                raise CameraError("COLOR_PROFILE_MISMATCH: active color profile differs from the request")
        yield model, pipeline, profiles
    finally:
        # Preserve the acquisition error if a disconnected device also fails to stop.
        failed = sys.exc_info()[0] is not None
        try:
            pipeline.stop()
        except RuntimeError as exc:
            if not failed:
                raise realsense._classify(exc, "STREAM_CLOSE_FAILED") from exc


class _SharedCapture:
    """Forward native Z16 before any ROS conversion. RGB is never used as depth."""

    def __init__(self, stack, heartbeat, use_front):
        self.heartbeat = heartbeat
        self.fps = {}
        self.status = {}
        self.front = None
        if use_front:
            from . import front_video
            self.front = stack.enter_context(front_video.reader())
            self.status.update(color_source="videohub", color_error="수신 대기")
            self.last_front_ns = None
        self.valid = {"color": 0, "depth": 0}
        self.reported = self.valid.copy()
        self.next_heartbeat_ns = 0

    def attach(self, stack, model, profiles):
        from .shared_depth import DepthServer

        self.metadata = realsense.depth_metadata(model, profiles["depth"])
        self.server = stack.enter_context(DepthServer())
        self.fps = {kind: profile.fps() for kind, profile in profiles.items()}
        self.status.pop("depth_error", None)
        self.status.update(model=model, width=profiles["depth"].width(), height=profiles["depth"].height(),
                           color_fps=self.fps.get("color"), depth_fps=self.fps["depth"])

    def observe(self, kind, frame, host_rx_ns, info, convert):
        if kind == "depth":
            raw, sample = realsense.frame_sample(frame, host_rx_ns, self.metadata)
            self.server.publish(raw, sample, self.metadata)
            pixels = depth_millimetres(raw, self.metadata["depth_scale_m"])
            valid = pixels.any()
        else:
            pixels = _ros_pixels(kind, frame, info, convert)
            valid = pixels.max() > pixels.min()
        if valid:
            self.valid[kind] += 1
        return pixels, valid

    def front_image(self, host_rx_ns, received_ns, publisher, message_type, time_type):
        pixels = self.front.latest()
        if pixels is None or pixels.max() == pixels.min():
            if self.last_front_ns is None or host_rx_ns - self.last_front_ns > 2_000_000_000:
                self.status["color_error"] = self.front.error or "미수신"
                self.valid["color"] = 0
            return
        # This independent front view has no SDK intrinsics or capture time.
        image = message_type()
        image.header.frame_id = "unitree_front_video"
        image.header.stamp = time_type(nanoseconds=received_ns).to_msg()
        image.height, image.width = pixels.shape[:2]
        image.encoding, image.step = "bgr8", 3 * image.width
        image.data = array("B", pixels.tobytes(order="C"))
        publisher.publish(image)
        self.last_front_ns = host_rx_ns
        self.status.pop("color_error", None)
        self.valid["color"] += 1

    def report(self, host_rx_ns):
        if self.heartbeat is None or host_rx_ns < self.next_heartbeat_ns:
            return
        if any(self.valid[k] == self.reported[k] for k in self.fps):
            return
        self.heartbeat(dict(self.status, monotonic_ns=host_rx_ns,
                            valid_color_frames=self.valid["color"], valid_depth_frames=self.valid["depth"]))
        self.reported = self.valid.copy()
        self.next_heartbeat_ns = host_rx_ns + 1_000_000_000


def start(args, *, shared=False, heartbeat=None):
    """Run until Ctrl+C; bounded timeouts distinguish a silent stream from a running one."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image

    kinds = ("color", "depth") if args.stream == "both" else (args.stream,)
    if shared:
        if args.stream not in ("both", "depth"):
            raise CameraError("INVALID_SHARED_PROFILE: depth is required")
        kinds = ("depth", "color") if args.stream == "both" else ("depth",)
    rclpy.init(args=[])
    node = None
    try:
        node = rclpy.create_node("g1_head_camera", enable_rosout=False, start_parameter_services=False)
        with ExitStack() as stack:
            backend, convert = _color_backend(args, stack) if "color" in kinds else (None, None)
            capture = _SharedCapture(stack, heartbeat, "color" not in kinds) if shared else None
            if capture and capture.front is not None:
                front_publisher = node.create_publisher(Image, FRONT_TOPIC, qos_profile_sensor_data)
            while True:
                try:
                    model, pipeline, profiles = stack.enter_context(open_camera(args, kinds, backend, shared=shared))
                    break
                except CameraError as error:
                    if not capture or capture.front is None:
                        raise
                    capture.status["depth_error"] = str(error)[:350]
                # Keep the independent front stream available while USB is busy.
                retry = time.monotonic() + 5.
                while time.monotonic() < retry:
                    if not rclpy.ok():
                        return
                    stamp = time.monotonic_ns()
                    capture.front_image(stamp, node.get_clock().now().nanoseconds, front_publisher, Image, Time)
                    capture.report(stamp)
                    time.sleep(.025)
            if capture:
                capture.attach(stack, model, profiles)
            if "color" in kinds:
                if realsense._enum_name(profiles["color"].format()) != "yuyv":
                    if args.color_backend == "cuda":
                        raise CameraError("COLOR_PROFILE_MISMATCH: expected native YUYV")
                    backend, convert = "sdk", None
                print(f"Color conversion backend: {backend}", flush=True)
            infos, publishers, clocks = {}, {}, {}
            for k in kinds:
                topic = f"{CAMERA_ROOT}/{k}"
                infos[k] = camera_info(profiles[k], f"g1_head_{k}_optical_frame", CameraInfo)
                publishers[k] = (node.create_publisher(Image, f"{topic}/{IMAGE_NAMES[k]}", qos_profile_sensor_data),
                                 node.create_publisher(CameraInfo, topic + "/camera_info", qos_profile_sensor_data))
                clocks[k] = FrameStamp()
            last_frame = {k: time.monotonic() for k in kinds}
            previous_number = dict.fromkeys(kinds)
            received = dict.fromkeys(kinds, 0)
            while rclpy.ok():
                ready, frames = pipeline.try_wait_for_frames(250)
                host_rx_ns = time.monotonic_ns()
                now = time.monotonic()
                received_ns = node.get_clock().now().nanoseconds
                for k in kinds:
                    frame = None
                    if ready:
                        frame = frames.get_depth_frame() if k == "depth" else frames.get_color_frame()
                    if frame and frame.get_frame_number() != previous_number[k]:
                        info = infos[k]
                        previous_number[k] = frame.get_frame_number()
                        received[k] += 1
                        stamp = Time(nanoseconds=clocks[k].nanoseconds(frame, received_ns)).to_msg()
                        if capture:
                            pixels, valid = capture.observe(k, frame, host_rx_ns, info, convert)
                            if valid:
                                last_frame[k] = now
                            # Slower RGB can recur in a frameset. Decimate each stream independently.
                            if capture.fps[k] == 60 and received[k] % 2 == 0:
                                continue
                            image = _ros_image(k, pixels, info, stamp, Image)
                        else:
                            last_frame[k] = now
                            image = image_message(k, frame, info, stamp, Image, convert)
                        info.header.stamp = stamp
                        publishers[k][0].publish(image)
                        publishers[k][1].publish(info)
                        if received[k] == 1:
                            print(f"{model} {k}: {image.width}x{image.height} {image.encoding} "
                                  f"→ {CAMERA_ROOT}/{k}/{IMAGE_NAMES[k]}", flush=True)
                for k in kinds:
                    if now - last_frame[k] >= args.timeout_s:
                        raise CameraError(f"NO_CAMERA_FRAMES: {k} had no frame for {args.timeout_s:g} seconds")
                if capture:
                    if capture.front is not None:
                        capture.front_image(host_rx_ns, received_ns, front_publisher, Image, Time)
                    capture.report(host_rx_ns)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
