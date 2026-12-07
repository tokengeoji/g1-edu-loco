# Author: Codex (IIC)
"""Publish MuJoCo sensor samples using the G1 ROS 2 camera conventions."""
from array import array
from contextlib import contextmanager

import mujoco
import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Header
from tf2_msgs.msg import TFMessage

from g1stairs.camera.publish import CAMERA_ROOT, IMAGE_NAMES


def transform(info, frame, stamp):
    msg = TransformStamped(header=Header(frame_id="world", stamp=stamp), child_frame_id=frame)
    x, y, z = info["translation_world_m"]
    pos = msg.transform.translation
    pos.x, pos.y, pos.z = x, y, z
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.asarray(info["rotation_to_world"], dtype=np.float64).ravel())
    rot = msg.transform.rotation
    rot.w, rot.x, rot.y, rot.z = map(float, quat)
    return msg


def camera_info(header, info):
    width, height = info["size_px"]
    fx, fy, cx, cy = (info[k] for k in ("fx_px", "fy_px", "cx_px", "cy_px"))
    msg = CameraInfo(header=header, width=width, height=height, distortion_model="plumb_bob")
    msg.d = [0.0] * 5
    msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return msg


class CameraPublisher:
    def __init__(self, node, stream):
        self.streams = {}
        for kind, name in IMAGE_NAMES.items():
            if stream not in ("both", kind):
                continue
            root = f"{CAMERA_ROOT}/{kind}"
            self.streams[kind] = (
                node.create_publisher(Image, f"{root}/{name}", qos_profile_sensor_data),
                node.create_publisher(CameraInfo, f"{root}/camera_info", qos_profile_sensor_data),
            )

    def publish(self, arrays, info, stamp):
        transforms = []
        for kind in self.streams:
            if kind == "depth":
                depth = arrays["depth_m"]
                pixels = np.where(np.isfinite(depth), np.rint(depth * 1000), 0).astype("<u2")
                encoding = "16UC1"
            else:
                pixels, encoding = arrays["rgb"][:, :, ::-1], "bgr8"
            frame = f"g1_head_{kind}_optical_frame"
            header = Header(stamp=stamp, frame_id=frame)
            calibration = camera_info(header, info)
            image = Image(header=header, height=calibration.height, width=calibration.width,
                          encoding=encoding, is_bigendian=0, step=pixels.nbytes // calibration.height)
            image.data = array("B", pixels.tobytes(order="C"))
            image_pub, info_pub = self.streams[kind]
            image_pub.publish(image)
            info_pub.publish(calibration)
            transforms.append(transform(info, frame, stamp))
        return transforms


class LidarPublisher:
    def __init__(self, node):
        self.cloud = node.create_publisher(PointCloud2, "/g1/lidar/points", qos_profile_sensor_data)
        self.fields = [PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                       for i, name in enumerate(("x", "y", "z"))]

    def publish(self, arrays, info, stamp):
        xyz = np.asarray(arrays["lidar_xyz_m"], dtype="<f4")
        height, width, _ = xyz.shape
        header = Header(stamp=stamp, frame_id=info["frame"])
        msg = PointCloud2(header=header, height=height, width=width, fields=self.fields,
                          is_bigendian=False, point_step=12, row_step=12 * width, is_dense=False)
        msg.data = array("B", xyz.tobytes(order="C"))
        self.cloud.publish(msg)
        return [transform(info, header.frame_id, stamp)]


@contextmanager
def sensor_publisher(sensor, *, stream="both"):
    rclpy.init(args=[])
    node = None
    try:
        node = rclpy.create_node(f"g1_sim_{sensor}", enable_rosout=False, start_parameter_services=False)
        publisher = CameraPublisher(node, stream) if sensor == "camera" else LidarPublisher(node)
        tf = node.create_publisher(TFMessage, "/tf", 10)

        def publish(arrays, info, stamp_ns):
            sec, nanosec = divmod(stamp_ns, 1_000_000_000)
            stamp = Time(sec=sec, nanosec=nanosec)
            tf.publish(TFMessage(transforms=publisher.publish(arrays, info, stamp)))

        yield publish
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
