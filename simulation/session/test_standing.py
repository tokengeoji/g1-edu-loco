# Author: Codex (IIC)
"""Physical stance regression using the pinned free-base G1 and its floor contacts."""

import unittest
from pathlib import Path

import mujoco
import numpy as np
import yaml

from simulation.session.standing import StandingController


class NeutralStanceTest(unittest.TestCase):
    def test_ten_seconds_supported_on_both_feet(self):
        vendor = Path(__file__).resolve().parents[1] / "vendor/unitree_rl_gym"
        config = yaml.safe_load((vendor / "deploy/deploy_mujoco/configs/g1.yaml").read_text())
        model = mujoco.MjModel.from_xml_path(config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", str(vendor)))
        model.opt.timestep = config["simulation_dt"]
        data = mujoco.MjData(model)
        data.qpos[7:] = config["default_angles"]  # Initial pose, before the first physics tick.
        mujoco.mj_forward(model, data)
        stand = StandingController(model, data, config["default_angles"])
        feet = {model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")}
        floor = model.geom("floor").id
        positions = []
        late_speeds = []
        initial_xy = data.qpos[:2].copy()
        self.assertEqual(model.neq, 0)
        for _ in range(500):
            stand.step()
            positions.append(data.qpos[:2].copy())
            self.assertGreater(data.xpos[stand.pelvis, 2], 0.75)
            self.assertGreater(data.xmat[stand.pelvis, 8], 0.995)
            if data.time >= 2.0:
                grounded = {int(model.geom_bodyid[geom]) for pair in data.contact.geom if floor in pair
                            for geom in pair if geom != floor}
                self.assertTrue(feet <= grounded)
                late_speeds.append(np.linalg.norm(data.qvel[:3]))
        positions = np.asarray(positions)
        self.assertAlmostEqual(data.time, 10.0, places=8)
        self.assertLess(np.max(np.linalg.norm(positions - initial_xy, axis=1)), 0.003)
        self.assertLess(np.max(np.linalg.norm(positions[99:] - positions[99], axis=1)), 0.0015)
        self.assertLess(max(late_speeds), 0.002)
        self.assertFalse(np.any(data.xfrc_applied))
        self.assertFalse(np.any(data.qfrc_applied))
        self.assertGreater(np.linalg.norm(data.qfrc_actuator[6:]), 1.0)


if __name__ == "__main__":
    unittest.main()
