# Author: Codex (IIC)
"""Encode and persist a single simulated RGB-D frame in the experiment run layout."""

import time

import numpy as np
from PIL import Image

from g1_recording.session import dump_line, write_json


SCALE_M = 0.001
MIN_M, MAX_M = 0.2, 5.0


def encode_depth(metres):
    valid = np.isfinite(metres) & (metres >= MIN_M) & (metres <= MAX_M)
    z16 = np.zeros(metres.shape, dtype=np.uint16)
    z16[valid] = np.rint(metres[valid] / SCALE_M).astype(np.uint16)
    return z16


def depth_preview(z16):
    # Brighter pixels are nearer. Black is reserved for missing depth.
    intensity = np.clip((MAX_M - z16 * SCALE_M) / (MAX_M - MIN_M), 0, 1)
    return np.where(z16 > 0, 1 + np.rint(intensity * 254), 0).astype(np.uint8)


def write_head_frame(out, rgb, z16, calibration, truth, simulation_time_s):
    (out / "frames").mkdir()
    frame_path = "frames/000000.npy"
    np.save(out / frame_path, z16, allow_pickle=False)
    with (out / "frames.jsonl").open("w", encoding="utf-8") as handle:
        dump_line(handle, {"frame_number": 0, "host_rx_monotonic_ns": time.monotonic_ns(),
                           "simulation_time_s": simulation_time_s, "file": frame_path})
    write_json(out / "calibration.json", calibration)
    write_json(out / "scene_truth.json", truth)
    Image.fromarray(rgb).save(out / "rgb.png")
    Image.fromarray(depth_preview(z16)).save(out / "depth_preview.png")
