# Author: Codex (IIC)
"""Transport for the unmodified G1-29DoF deploy controller on domain 0 / lo."""
import ctypes as ct

import numpy as np


class PublicDDS:
    def __init__(self):
        self.lib = ct.CDLL("/usr/local/lib/libg1_public_dds.so")
        self.lib.g1_public_open.argtypes = [ct.c_char_p, ct.c_size_t]
        self.lib.g1_public_open.restype = ct.c_void_p
        self.lib.g1_public_publish.argtypes = [
            ct.c_void_p, ct.c_double, np.ctypeslib.ndpointer(np.float64, shape=(97,), flags="C"),
            ct.c_uint16, ct.c_float, ct.c_float, ct.c_float, ct.c_char_p, ct.c_size_t,
        ]
        self.lib.g1_public_read.argtypes = [
            ct.c_void_p, np.ctypeslib.ndpointer(np.float32, shape=(5, 29), flags="C"),
        ]
        self.lib.g1_public_close.argtypes = [ct.c_void_p]
        self.lib.g1_public_close.restype = None
        self.error = ct.create_string_buffer(1024)
        self.handle = self.lib.g1_public_open(self.error, len(self.error))
        if not self.handle:
            raise RuntimeError(self.error.value.decode(errors="replace"))
        self.measured = np.empty(97)

    def publish(self, time_s, q, dq, tau, quat, gyro, accel, buttons=0, vx=0., vy=0., wz=0.):
        self.measured[:29] = q
        self.measured[29:58] = dq
        self.measured[58:87] = tau
        self.measured[87:91] = quat
        self.measured[91:94] = gyro
        self.measured[94:] = accel
        if not self.handle or not self.lib.g1_public_publish(
            self.handle, time_s, self.measured, buttons, vx, vy, wz, self.error, len(self.error)
        ):
            raise RuntimeError(self.error.value.decode(errors="replace") or "SDK bridge is closed")

    def read(self):
        """Latest fresh (q, dq, kp, kd, tau) targets in HG order, or None."""
        output = np.empty((5, 29), dtype=np.float32)
        if self.handle and self.lib.g1_public_read(self.handle, output):
            return tuple(output)
        return None

    def close(self):
        if self.handle:
            self.lib.g1_public_close(self.handle)
            self.handle = None
