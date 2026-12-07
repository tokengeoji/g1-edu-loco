# Author: Codex (IIC)
"""Capture an ideal RGB-D frame and a 3D ray scan at one MuJoCo simulation time."""

import copy
import json
import math
from pathlib import Path
import struct
import tempfile
import zlib

import mujoco
import numpy as np


WIDTH, HEIGHT = 320, 240
CAMERA_MODEL = "mujoco_ideal_pinhole"
DEPTH_ENCODING = "optical-axis metres, NaN for missing pixels"
CAMERA_RANGE_M = (0.2, 5.0)
LIDAR_RANGE_M = (0.1, 40.0)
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


def read_camera(model, data, renderer=None):
    if renderer is None:
        with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            return read_camera(model, data, renderer)
    camera = model.camera("front_rgbd")
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=camera.id)
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    depth = renderer.render()
    far_clip = model.stat.extent * model.vis.map.zfar
    valid = (depth >= CAMERA_RANGE_M[0]) & (depth <= CAMERA_RANGE_M[1]) & (depth < far_clip * 0.99999)
    depth[~valid] = np.nan
    focal_px = 0.5 * HEIGHT / math.tan(math.radians(model.cam_fovy[camera.id]) / 2)
    # MuJoCo camera axes are right/up/back. Optical axes are right/down/forward.
    optical_to_world = data.cam_xmat[camera.id].reshape(3, 3) @ np.diag([1, -1, -1])
    info = {
        "model": CAMERA_MODEL, "frame": "front_rgbd_optical", "size_px": [WIDTH, HEIGHT],
        "fx_px": focal_px, "fy_px": focal_px, "cx_px": (WIDTH - 1) / 2, "cy_px": (HEIGHT - 1) / 2,
        "translation_world_m": data.cam_xpos[camera.id].tolist(),
        "rotation_to_world": optical_to_world.tolist(),
        "depth": DEPTH_ENCODING, "range_m": CAMERA_RANGE_M,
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
    # The lab scene puts world/target geometry in group 0 and robot geometry in 1/2.
    scene_geoms = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    mujoco.mj_multiRay(model, data, site.xpos, world_rays.ravel(), scene_geoms, 1, -1,
                       geom_ids, distances, n, LIDAR_RANGE_M[1])
    distances[(geom_ids < 0) | (distances < LIDAR_RANGE_M[0]) | (distances > LIDAR_RANGE_M[1])] = np.nan
    points = directions * distances.reshape(*azimuth.shape, 1)
    info = {
        "frame": "mid360_link", "axes": "x forward, y left, z up",
        "translation_world_m": site.xpos.tolist(), "rotation_to_world": rotation.tolist(),
        "scan": "instantaneous ray grid, NaN for missing returns",
        "layout": ["elevation", "azimuth", "xyz_m"], "elevation_deg": ELEVATION_DEG.tolist(),
        "azimuth_start_deg": 0, "azimuth_step_deg": 1, "azimuth_count": len(AZIMUTH_DEG),
        "range_m": LIDAR_RANGE_M,
    }
    return points.astype(np.float32), info


def capture(model, data, output_dir, *, scene_info=None):
    """Publish a new frame directory and return its path. Call from the physics owner thread."""
    # mj_step integrates qpos after computing the transforms. Recompute those at
    # the recorded time on a private copy so reading a frame cannot change physics.
    sample = copy.copy(data)
    mujoco.mj_forward(model, sample)
    rgb, depth, camera = read_camera(model, sample)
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
