# Author: Codex (IIC)
"""Check the installed EDU scene presets inside the MuJoCo development container."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_g1_edu as scenes


class TerrainPresetsTest(unittest.TestCase):
    def test_presets_preserve_edits_and_have_contact_geometry_at_expected_heights(self):
        # Group 0 contains just the experiment terrain and Unitree's floor.
        terrain_groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        heights = {
            "flat": [(1.0, 0.0)],
            "stairs": [(0.7, 0.0), (1.0, .15), (1.35, .30), (1.70, .45), (2.05, .60), (2.6, .60)],
            "ramp": [(0.7, 0.0), (1.55, 0.7 * np.tan(np.deg2rad(12))),
                     (2.6, 1.4 * np.tan(np.deg2rad(12)))],
        }
        with tempfile.TemporaryDirectory() as tmp:
            flat = Path(tmp) / "scene.xml"
            with patch.object(scenes, "DEFAULT_SCENE", flat):
                for terrain, samples in heights.items():
                    with self.subTest(terrain=terrain):
                        path = scenes.ensure_scene(terrain)
                        self.assertEqual(path, flat if terrain == "flat" else flat.with_name(terrain + ".xml"))
                        model = mujoco.MjModel.from_xml_path(str(path))
                        data = mujoco.MjData(model)
                        mujoco.mj_forward(model, data)
                        self.assertEqual(model.nu, 29)
                        self.assertEqual(sum(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE), 1)
                        self.assertGreaterEqual(model.camera("front_rgbd").id, 0)
                        self.assertGreaterEqual(model.site("mid360_link").id, 0)
                        for x, height in samples:
                            geom_id = np.array([-1], dtype=np.int32)
                            distance = mujoco.mj_ray(model, data, [x, 0, 2], [0, 0, -1],
                                                     terrain_groups, 1, -1, geom_id)
                            self.assertAlmostEqual(2 - distance, height, places=6)
                            self.assertNotEqual(model.geom_contype[geom_id[0]], 0)
                flat.write_text("my edited scene")
                scenes.ensure_scene("stairs")
                self.assertEqual(scenes.ensure_scene().read_text(), "my edited scene")


if __name__ == "__main__":
    unittest.main()
