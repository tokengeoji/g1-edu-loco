# Author: Codex (IIC)
"""CUDA preprocessing for the B0 calibrated depth crop only."""
import ctypes as ct
from pathlib import Path
import weakref

import numpy as np


class CudaDepth:
    def __init__(self, reference):
        self.lib = ct.CDLL(str(Path(__file__).with_name("_stair_depth.so")))
        self.lib.depth_alloc.argtypes = [ct.POINTER(ct.c_void_p)]
        self.lib.depth_alloc.restype = ct.c_char_p
        self.lib.depth_free.argtypes = [ct.c_void_p]
        self.lib.depth_free.restype = None
        self.lib.depth_run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_double, ct.c_void_p]
        self.lib.depth_run.restype = ct.c_char_p
        self.buf = ct.c_void_p()
        error = self.lib.depth_alloc(ct.byref(self.buf))
        if error:
            raise RuntimeError(f"CUDA 깊이 초기화 실패 · {error.decode()}")
        weakref.finalize(self, self.lib.depth_free, self.buf)
        test = (np.arange(18 * 32, dtype=np.uint16) * 7).reshape(1, 18, 32)
        if not np.allclose(self(test, .001), reference(test, .001), rtol=1.e-6, atol=1.e-7):
            raise RuntimeError("CUDA 깊이 전처리와 CPU 기준값 불일치")

    def __call__(self, z16, scale):
        if (z16.dtype != np.uint16 or z16.ndim != 3 or z16.shape[1:] != (18, 32)
                or not np.isfinite(scale) or scale <= 0):
            raise ValueError("CUDA 깊이 입력 형식·단위 오류")
        if (z16 == 0).all(axis=(1, 2)).any():
            raise ValueError("깊이 전체 결측")
        result = np.empty(z16.shape, dtype=np.float32)
        for raw, image in zip(np.ascontiguousarray(z16), result):
            error = self.lib.depth_run(self.buf, raw.ctypes.data, scale, image.ctypes.data)
            if error:
                raise RuntimeError(f"CUDA 깊이 변환 실패 · {error.decode()}")
        return result
