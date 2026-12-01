# Author: Codex (IIC)
"""Verify the camera's GPU-to-renderer synchronization on native Preview 4."""

import json
import os
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

from simulation.session.client import SimClient, SimError


@unittest.skipUnless(find_spec("isaacgym") and Path("/dev/nvidia0").exists(), "requires Preview 4 and an NVIDIA GPU")
class TestNativeCamera(unittest.TestCase):
    def test_headless_depth_tracks_the_settled_robot_and_measures_the_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            environment = dict(os.environ, G1_SIM_SOCKET=str(root / "test.sock"), G1_SIM_RUNS_DIR=tmp)
            with (root / "server.log").open("w+") as log, subprocess.Popen(
                [sys.executable, "-m", "simulation.isaacgym.run", "--headless"],
                env=environment, stdout=log, stderr=subprocess.STDOUT
            ) as server:
                try:
                    client = SimClient(environment["G1_SIM_SOCKET"])
                    deadline = time.monotonic() + 75
                    while server.poll() is None and time.monotonic() < deadline:
                        try:
                            state = client.pause()
                            break
                        except SimError:
                            time.sleep(.1)
                    else:
                        log.seek(0)
                        self.fail("Isaac Gym did not start. " + log.read()[-2000:])
                    capture = client.capture_camera("flat")
                    self.assertEqual(capture["fsm_id"], 502)
                    folder = Path(capture["directory"])
                    camera = json.loads((folder / "calibration.json").read_text())
                    k = json.loads((folder / "manifest.json").read_text())["intrinsics"]
                    origin = np.array(camera["translation_m"])
                    np.testing.assert_allclose(origin - state["base_position_m"], [.091, 0, .434], atol=.04)
                    depth = np.load(folder / "frames/000000.npy") * .001
                    row, col = np.indices(depth.shape)
                    down = np.array(camera["rotation"])[2]
                    z = origin[2] + depth * (down[0] * (col - k["cx"]) / k["fx"]
                                              + down[1] * (row - k["cy"]) / k["fy"] + down[2])
                    valid = depth > 0
                    self.assertGreater(valid.mean(), .5)
                    self.assertLess(np.median(np.abs(z[valid])), .01)
                    # Late mesh insertion can remove ground contacts for the entire
                    # articulated G1, including a subsequent reset to level ground.
                    custom = client.terrain("stairs", steps=6, step_height=.12, step_depth=.30)
                    flat = client.terrain("flat")
                    for state in (custom, flat):
                        self.assertIsNone(state["outcome"])
                        self.assertFalse(state["viewer_open"])
                        self.assertAlmostEqual(state["base_position_m"][2], .784, delta=.04)
                finally:
                    server.terminate()
