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
        from scipy.spatial.transform import Rotation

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
                    manifest = json.loads((folder / "manifest.json").read_text())
                    self.assertEqual(manifest["model"], "unitree_g1_29dof")
                    self.assertEqual(manifest["mount_link"], "torso_link")
                    k = manifest["intrinsics"]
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
                    # Moving all three joints distinguishes a torso-mounted sensor
                    # from a camera that still follows the pelvis of the 12-DOF model.
                    initial = np.array(state["waist_position_rad"])
                    client.resume()
                    client.waist(.20, .07, -.07)
                    deadline = time.monotonic() + 6
                    while time.monotonic() < deadline:
                        state = client.status()
                        delta = np.array(state["waist_position_rad"]) - initial
                        if delta[0] > .10 and delta[1] > .025 and delta[2] < -.025:
                            break
                        time.sleep(.02)
                    else:
                        self.fail(f"Three independent waist joints did not respond: {delta}")
                    state = client.pause()
                    capture = client.capture_camera("articulated")
                    art = json.loads((Path(capture["directory"]) / "calibration.json").read_text())
                    # URDF axes from pelvis to torso are Z, X, Y (intrinsic).
                    root = Rotation.from_quat(np.roll(state["base_orientation_wxyz"], -1))
                    torso = root * Rotation.from_euler("ZXY", state["waist_position_rad"])
                    down_angle = np.deg2rad(28)
                    forward = torso.apply([np.cos(down_angle), 0, -np.sin(down_angle)])
                    right = torso.apply([0, -1, 0])
                    optical = np.asarray(art["rotation"])
                    np.testing.assert_allclose(optical[:, 2], forward, atol=.01)
                    np.testing.assert_allclose(optical[:, 0], right, atol=.01)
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
