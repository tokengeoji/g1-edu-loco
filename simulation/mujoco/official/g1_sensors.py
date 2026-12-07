# Author: Codex (IIC)
"""Capture a stereo-limited RGB-D frame and a 3D ray scan at one MuJoCo simulation time."""

import copy
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import zlib

import mujoco
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth_profile import (CAMERA_RANGE_M, DEPTH_UNIT_M, DEPTH_VGA_HFOV_DEG,
                           DEPTH_VGA_VFOV_DEG, STEREO_BASELINE_M, quantize_depth_m)

WIDTH, HEIGHT = 640, 480
CAMERA_MODEL = "mujoco_rectified_stereo"
LEGACY_CAMERA_MODEL = "mujoco_ideal_pinhole"
DEPTH_ENCODING = "optical-axis metres, NaN for missing pixels"
# Livox MID-360 specs: 0.1–0.2 m is reference-only, 40 m at 10% reflectivity.
LIDAR_RANGE_M = (0.2, 40.0)
AZIMUTH_DEG = np.arange(360)
ELEVATION_DEG = np.linspace(-7.0, 52.0, 16)


def write_rgb_png(path, rgb):
    """Write the renderer's RGB8 pixels using PNG's unfiltered scanline format."""
    def chunk(kind, payload):
        checksum = zlib.crc32(kind + payload)
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)

    height, width, _ = rgb.shape
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = b"".join(b"\0" + row.tobytes() for row in rgb)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def stereo_depth(left, right, focal_px, far_clip):
    """Reject samples outside the working range or hidden from the right imager."""
    lo, hi = CAMERA_RANGE_M
    valid = np.isfinite(left) & (left >= lo) & (left <= hi) & (left < far_clip * .99999)
    z = np.where(valid, left, 1.)
    u_right = np.arange(left.shape[1]) - focal_px * STEREO_BASELINE_M / z
    valid &= (u_right >= 0) & (u_right <= left.shape[1] - 1)
    # Surface visibility at the nearest right-image pixel. Tolerance is one
    # output depth unit for subpixel sampling, not a device noise estimate.
    col = np.clip(np.rint(u_right).astype(int), 0, left.shape[1] - 1)
    right_z = np.take_along_axis(right, col, axis=1)
    right_valid = np.isfinite(right_z) & (right_z > 0) & (right_z < far_clip * .99999)
    visible = right_z + DEPTH_UNIT_M >= left
    # A thin edge visible only on the left may reproject onto far background.
    # Require its disparity to agree within one projected pixel on the right.
    right_disp = focal_px * STEREO_BASELINE_M / np.where(right_valid, right_z, 1.)
    agrees = np.abs(focal_px * STEREO_BASELINE_M / z - right_disp) <= 1.
    return quantize_depth_m(np.where(valid & right_valid & visible & agrees, left, np.nan))


def read_camera(model, data, renderer=None, *, stream="both"):
    if stream not in ("color", "depth", "both"):
        raise ValueError(f"Unknown camera stream {stream}")
    if renderer is None:
        with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            return read_camera(model, data, renderer, stream=stream)
    camera = model.camera("front_rgbd")
    vfov = float(model.cam_fovy[camera.id])
    focal_px = 0.5 * HEIGHT / math.tan(math.radians(vfov) / 2)
    hfov = math.degrees(2 * math.atan(0.5 * WIDTH / focal_px))
    if not (0 < hfov <= DEPTH_VGA_HFOV_DEG and 0 < vfov <= DEPTH_VGA_VFOV_DEG):
        raise ValueError("front_rgbd exceeds the nominal D435i VGA depth field of view")
    # MuJoCo camera axes are right/up/back. Optical axes are right/down/forward.
    optical_to_world = data.cam_xmat[camera.id].reshape(3, 3) @ np.diag([1, -1, -1])
    renderer.update_scene(data, camera=camera.id)
    rgb = depth = None
    if stream in ("color", "both"):
        renderer.disable_depth_rendering()
        rgb = renderer.render()
    if stream in ("depth", "both"):
        renderer.enable_depth_rendering()
        left = renderer.render()
        for eye in renderer.scene.camera:
            eye.pos[:] += optical_to_world[:, 0] * STEREO_BASELINE_M
        right = renderer.render()
        depth = stereo_depth(left, right, focal_px, model.stat.extent * model.vis.map.zfar)
    info = {
        "model": CAMERA_MODEL, "frame": "front_rgbd_optical", "size_px": [WIDTH, HEIGHT],
        "fx_px": focal_px, "fy_px": focal_px, "cx_px": (WIDTH - 1) / 2, "cy_px": (HEIGHT - 1) / 2,
        "translation_world_m": data.cam_xpos[camera.id].tolist(),
        "rotation_to_world": optical_to_world.tolist(),
        "depth": DEPTH_ENCODING, "range_m": CAMERA_RANGE_M, "depth_unit_m": DEPTH_UNIT_M,
        "fov_deg": [hfov, vfov], "stereo_baseline_m": STEREO_BASELINE_M, "stream": stream,
        "source": "MuJoCo rectified stereo visibility, RGB aligned to left depth optics",
        "unmodeled": ["device calibration", "IR matching and scene reflectance",
                      "optical noise", "exposure and USB latency"],
    }
    return rgb, depth, info


def read_lidar(model, data):
    site = data.site("mid360_link")
    azimuth, elevation = np.meshgrid(np.deg2rad(AZIMUTH_DEG), np.deg2rad(ELEVATION_DEG))
    directions = np.stack([np.cos(elevation) * np.cos(azimuth),
                           np.cos(elevation) * np.sin(azimuth), np.sin(elevation)], axis=-1)
    rotation = site.xmat.reshape(3, 3)
    world_rays = directions.reshape(-1, 3) @ rotation.T
    n = len(world_rays)
    distances = np.empty(n, dtype=np.float64)
    geom_ids = np.empty(n, dtype=np.int32)
    # Include the visible robot shell so a beam cannot see an obstacle through a limb.
    # Group 2 in this scene contains collision proxies hidden from optical sensors.
    scan_groups = np.array([1, 1, 0, 1, 1, 1], dtype=np.uint8)
    mujoco.mj_multiRay(model, data, site.xpos, world_rays.ravel(), scan_groups, 1, -1,
                       geom_ids, distances, n, LIDAR_RANGE_M[1])
    valid = (geom_ids >= 0) & (distances >= LIDAR_RANGE_M[0]) & (distances <= LIDAR_RANGE_M[1])
    if np.any(valid):
        robot_root = model.body_rootid[model.site_bodyid[site.id]]
        # Robot self-returns are removed only AFTER first-hit visibility is resolved.
        hit_bodies = model.geom_bodyid[geom_ids[valid]]
        valid[valid] = model.body_rootid[hit_bodies] != robot_root
    distances[~valid] = np.nan
    points = directions * distances.reshape(*azimuth.shape, 1)
    info = {
        "frame": "mid360_link", "axes": "x forward, y left, z up",
        "translation_world_m": site.xpos.tolist(), "rotation_to_world": rotation.tolist(),
        "scan": "instantaneous ray grid, NaN for missing returns",
        "layout": ["elevation", "azimuth", "xyz_m"], "elevation_deg": ELEVATION_DEG.tolist(),
        "azimuth_start_deg": 0, "azimuth_step_deg": 1, "azimuth_count": len(AZIMUTH_DEG),
        "range_m": LIDAR_RANGE_M, "source": "MuJoCo first-return rays with robot occlusion",
        "unmodeled": ["non-repetitive sampling", "within-scan motion", "reflectivity and intensity",
                      "range noise", "device and network latency"],
    }
    return points.astype(np.float32), info


def capture(model, data, output_dir, *, scene_info=None, camera_stream="both"):
    """Publish a new frame directory and return its path. Call from the physics owner thread."""
    # mj_step integrates qpos after computing the transforms. Recompute those at
    # the recorded time on a private copy so reading a frame cannot change physics.
    sample = copy.copy(data)
    mujoco.mj_forward(model, sample)
    rgb, depth, camera = read_camera(model, sample, stream=camera_stream)
    points, lidar = read_lidar(model, sample)
    frame = {"sim_time_s": float(sample.time), "camera": camera, "lidar": lidar}
    if scene_info:
        frame.update(scene_info)
    return save_frame(output_dir, frame, rgb=rgb, depth_m=depth, lidar_xyz_m=points)


def save_frame(output_dir, frame, *, rgb=None, depth_m=None, lidar_xyz_m=None):
    """Atomically save the signals provided by one or more enabled sensors."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".frame-", dir=root) as tmp:
        stage = Path(tmp) / "sample"
        stage.mkdir()
        if rgb is not None:
            write_rgb_png(stage / "rgb.png", rgb)
        if depth_m is not None:
            np.save(stage / "depth_m.npy", depth_m, allow_pickle=False)
        if lidar_xyz_m is not None:
            np.save(stage / "lidar_xyz_m.npy", lidar_xyz_m, allow_pickle=False)
        (stage / "frame.json").write_text(json.dumps(frame, indent=2, allow_nan=False) + "\n")
        final = root / Path(tmp).name.lstrip(".")
        stage.rename(final)
    return final
