# Author: Codex (IIC)
"""Project calibrated RealSense rays with CUDA. Run directly to test without a camera."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from .projection import Calibration, _cpu_points, camera_rays


@lru_cache(maxsize=1)
def _kernel():
    try:
        fn = ct.CDLL(str(Path(__file__).with_name("_projection.so"))).project_z16
    except (OSError, AttributeError) as exc:
        raise ValueError(f"CUDA_PROJECTION_UNAVAILABLE: check the GPU image and _projection.so: {exc}") from exc
    fn.argtypes = [ct.c_void_p] * 4 + [ct.c_double, ct.c_int, ct.c_void_p]
    fn.restype = ct.c_char_p
    return fn


def project(depth, rays, scale, calibration):
    # SDK rays include the recorded lens distortion and have float32 precision.
    depth = np.ascontiguousarray(depth, dtype=np.uint16)
    rays = np.ascontiguousarray(rays, dtype=np.float32)
    rotation = np.ascontiguousarray(calibration.rotation, dtype=np.float64)
    translation = np.ascontiguousarray(calibration.translation_m, dtype=np.float64)
    if (depth.ndim != 2 or not 0 < depth.size <= 2**31 - 256 or rays.shape != depth.shape + (3,)
            or rotation.shape != (3, 3) or translation.shape != (3,)):
        raise ValueError("invalid CUDA projection dimensions")
    points = np.empty(rays.shape, dtype=np.float64)
    error = _kernel()(depth.ctypes.data, rays.ctypes.data, rotation.ctypes.data,
                      translation.ctypes.data, scale, depth.size, points.ctypes.data)
    if error:
        raise ValueError(f"CUDA_PROJECTION_FAILED: {error.decode()}")
    return points


def self_test():
    rays = camera_rays(dict(width=19, height=15, fx=12., fy=13., cx=9., cy=7.,
                            distortion="brown_conrady", coefficients=[0.01, -0.001, 0., 0., 0.]))
    depth = np.arange(19 * 15, dtype=np.uint16).reshape(15, 19) * 17
    depth[-1, -1] = 65535
    pose = Calibration.from_mapping(dict(rotation=[[0, 0, 1], [-1, 0, 0], [0, -1, 0]],
                                         translation_m=[0.1, -0.2, 1.25]))
    expected = _cpu_points(depth, rays, 0.001, pose)
    actual = project(depth, rays, 0.001, pose)
    if not np.allclose(actual, expected, rtol=0, atol=1e-10, equal_nan=True):
        raise ValueError("CUDA_PROJECTION_MISMATCH: XYZ differs from calibrated CPU output")
    print(f"CUDA Z16 → XYZ passed, max error {np.nanmax(np.abs(actual - expected)):.3g} m")


if __name__ == "__main__":
    try:
        self_test()
    except ValueError as exc:
        sys.exit(str(exc))
