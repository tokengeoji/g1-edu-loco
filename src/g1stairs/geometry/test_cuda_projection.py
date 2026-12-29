# Author: Codex (IIC)
import ctypes as ct
import os
import unittest
from unittest.mock import patch

import numpy as np

from . import cuda_projection
from .projection import Calibration, deproject


class ProjectionBackendTest(unittest.TestCase):
    def setUp(self):
        self.depth = np.array([[0, 1000]], dtype=">u2")
        self.rays = np.array([[[0., 0., 1.], [0.5, -0.25, 1.]]], dtype=np.float32)
        self.pose = Calibration(np.eye(3), np.array([0., 0., 1.]), "survey")
        self.expected = np.array([[[np.nan]*3, [0.5, -0.25, 2.]]])
        self.args = self.depth, self.rays, 0.001, self.pose

    @patch.object(cuda_projection, "_kernel")
    def test_cpu_default_and_simulation_skip_cuda(self, kernel):
        with patch.dict(os.environ):
            os.environ.pop("G1_STAIR_PROJECTION_BACKEND", None)
            np.testing.assert_allclose(deproject(*self.args), self.expected)
            os.environ["G1_STAIR_PROJECTION_BACKEND"] = "cuda"
            np.testing.assert_allclose(deproject(*self.args, simulated=True), self.expected)
        kernel.assert_not_called()

    @patch.dict(os.environ, G1_STAIR_PROJECTION_BACKEND="cuda")
    @patch.object(cuda_projection, "_kernel")
    def test_cuda_receives_native_depth_and_preserves_invalid_points(self, kernel):
        def run(depth, rays, rotation, translation, scale, count, output):
            self.assertEqual(ct.string_at(depth, 2 * count), self.depth.astype(np.uint16).tobytes())
            self.assertEqual(ct.string_at(rays, 12 * count), self.rays.tobytes())
            self.assertEqual(ct.string_at(rotation, 72), self.pose.rotation.tobytes())
            self.assertEqual(ct.string_at(translation, 24), self.pose.translation_m.tobytes())
            self.assertEqual(scale, 0.001)
            ct.memmove(output, self.expected.ctypes.data, self.expected.nbytes)
        kernel.return_value.side_effect = run
        np.testing.assert_allclose(deproject(*self.args), self.expected)
        kernel.return_value.assert_called_once()

    @patch.dict(os.environ, G1_STAIR_PROJECTION_BACKEND="cuda")
    @patch.object(cuda_projection, "_kernel")
    def test_cuda_error_does_not_return_fake_measurements(self, kernel):
        kernel.return_value.return_value = b"no device"
        with self.assertRaisesRegex(ValueError, "CUDA_PROJECTION_FAILED: no device"):
            deproject(*self.args)
