# Author: Codex (IIC)
"""Optional Jetson YUYV conversion. Run this module to test CUDA without a camera."""

from contextlib import contextmanager
import ctypes as ct
import os
from pathlib import Path
import sys

import numpy as np

from .realsense import CameraError


def _library():
    path = os.environ.get("G1_CAMERA_CUDA_LIBRARY", Path(__file__).with_name("_yuyv_cuda.so"))
    try:
        lib = ct.CDLL(str(path))
        lib.yuyv_alloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
        lib.yuyv_alloc.restype = ct.c_char_p
        lib.yuyv_convert.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int]
        lib.yuyv_convert.restype = ct.c_char_p
        lib.yuyv_free.argtypes = [ct.c_void_p]
        lib.yuyv_free.restype = None
        return lib
    except (OSError, AttributeError) as exc:
        raise CameraError(f"CUDA_UNAVAILABLE: build yuyv_cuda.cu for the GPU image and check {path}: {exc}") from exc


@contextmanager
def converter(width, height):
    """Reserve device buffers and verify the kernel before processing live frames."""
    if min(width, height) <= 0 or width % 2 or width * height > (2**31 - 1) // 5:
        raise CameraError("COLOR_FORMAT_MISMATCH: invalid CUDA YUYV dimensions")
    lib = _library()
    storage = ct.c_void_p()
    capacity = max(6, width * height)
    error = lib.yuyv_alloc(ct.byref(storage), capacity)
    if error:
        raise CameraError(f"CUDA_UNAVAILABLE: check the NVIDIA container runtime: {error.decode()}")

    def convert(packed):
        if (packed.dtype != np.uint8 or packed.ndim != 3 or packed.shape[2] != 2
                or packed.shape[1] % 2 or not 0 < packed.size // 2 <= capacity):
            raise CameraError("COLOR_FORMAT_MISMATCH: invalid CUDA YUYV input")
        packed = np.ascontiguousarray(packed)
        output = np.empty((*packed.shape[:2], 3), dtype=np.uint8)
        error = lib.yuyv_convert(storage, packed.ctypes.data, output.ctypes.data, packed.size // 2)
        if error:
            raise CameraError(f"CUDA_CONVERSION_FAILED: {error.decode()}")
        return output

    try:
        test = np.array([16, 128, 235, 128, 81, 90, 145, 240, 41, 240, 210, 110], np.uint8)
        expected = [[0, 0, 0], [255, 255, 255], [0, 0, 254], [73, 74, 255], [255, 0, 0], [255, 197, 197]]
        if not np.array_equal(convert(test.reshape(1, 6, 2))[0], expected):
            raise CameraError("CUDA_SELF_TEST_FAILED: YUYV kernel returned unexpected BGR8 pixels")
        yield convert
    finally:
        lib.yuyv_free(storage)
        capacity = 0


if __name__ == "__main__":
    try:
        with converter(640, 480) as convert:
            frame = np.full((480, 640, 2), (16, 128), dtype=np.uint8)
            if np.any(convert(frame)):
                raise CameraError("CUDA_SELF_TEST_FAILED: invalid 640x480 black frame")
            print("CUDA YUYV → BGR8 passed (known colors and 640x480 black frame)")
    except CameraError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
