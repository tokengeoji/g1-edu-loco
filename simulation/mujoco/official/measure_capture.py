# Author: Codex (IIC)
"""Measure terrain from one saved MuJoCo optical-depth frame in world coordinates."""
import argparse
import json
from pathlib import Path

import numpy as np

from g1_sensors import CAMERA_MODEL, DEPTH_ENCODING, LEGACY_CAMERA_MODEL
from g1stairs.geometry.projection import Calibration
from g1stairs.geometry.surfaces import MeasurementOptions, measure_surfaces


def measure(directory):
    meta = json.loads((directory / "frame.json").read_text())
    if not isinstance(meta, dict):
        raise ValueError("expected a MuJoCo frame.json object")
    camera = meta.get("camera")
    # Older simulator captures identify the virtual camera by its optical frame and encoding.
    if not isinstance(camera, dict) or camera.get("model", LEGACY_CAMERA_MODEL) not in (CAMERA_MODEL, LEGACY_CAMERA_MODEL) or (
        camera.get("frame") != "front_rgbd_optical" or camera.get("depth") != DEPTH_ENCODING
    ):
        raise ValueError("expected a MuJoCo front_rgbd_optical depth capture in metres")
    sample_time = float(meta["sim_time_s"])
    if not np.isfinite(sample_time) or sample_time < 0:
        raise ValueError("invalid simulation time")
    depth = np.load(directory / "depth_m.npy", allow_pickle=False)
    if not isinstance(depth, np.ndarray) or depth.dtype.kind != "f" or depth.ndim != 2 or (
        min(depth.shape) < 2 or camera["size_px"] != list(depth.shape[::-1])
    ):
        raise ValueError("depth_m.npy must be a float image matching the recorded camera size")
    if np.isinf(depth).any() or np.any(depth <= 0):
        raise ValueError("expected positive axial depths with NaN for missing pixels")
    fx, fy, cx, cy = (float(camera[key]) for key in ("fx_px", "fy_px", "cx_px", "cy_px"))
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        raise ValueError("invalid MuJoCo pinhole intrinsics")
    # The stock scenes place the horizontal floor at world z=0. A custom scene may not.
    ground = 0.0 if meta.get("terrain") in ("flat", "stairs", "ramp") else None
    calibration = Calibration.from_mapping(dict(rotation=camera["rotation_to_world"],
                                               translation_m=camera["translation_world_m"],
                                               frame_id="world", ground_z_m=ground))
    v, u = np.indices(depth.shape)
    optical = np.stack(((u - cx) * depth / fx, (v - cy) * depth / fy, depth), axis=-1)
    points = optical @ calibration.rotation.T + calibration.translation_m
    result = measure_surfaces(points, calibration.translation_m, ground, MeasurementOptions())
    fields = ("surface_id", "z_m", "riser_height_m", "riser_status", "tread_depth_m", "width_m", "dimension_status")
    return {
        "capture": str(directory), "camera_model": camera.get("model", LEGACY_CAMERA_MODEL), "frame_id": calibration.frame_id,
        "sim_time_s": sample_time, "terrain": meta.get("terrain"), "scene": meta.get("scene"),
        "status": result["status"], "valid_depth_sample_count": result["valid_depth_sample_count"],
        "ground_reference_m": ground, "ground_observed": result["ground_observed"],
        "treads": [{key: tread[key] for key in fields} for tread in result["treads"]],
        "stair_flight_count": len(result["stair_flights"]), "stair_flights": result["stair_flights"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="g1 stairs measure", description=__doc__)
    parser.add_argument("capture", type=Path, help="directory printed by g1 camera capture or g1-sim capture")
    args = parser.parse_args()
    try:
        print(json.dumps(measure(args.capture), ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError, EOFError) as error:
        parser.exit(1, f"g1 stairs measure: {error}\n")
