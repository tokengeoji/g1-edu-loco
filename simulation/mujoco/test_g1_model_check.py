# Author: Codex (IIC)
"""Exercise robot-physics validation on the installed G1 assets."""
import copy
import unittest
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from simulation.mujoco.g1_model_check import _reference, _reference_file, verify_robot_model


class RobotModelCheckTest(unittest.TestCase):
    def test_permits_world_terrain_and_camera_with_narrower_joint_limit(self):
        path = _reference_file()
        xml = ET.parse(path).getroot()
        xml.find("compiler").set("meshdir", str(path.parent / "meshes"))
        ET.SubElement(xml.find("worldbody"), "geom", name="obstacle", type="box", size=".3 .4 .2")
        ET.SubElement(xml.find(".//body[@name='torso_link']"), "camera", name="added_camera")
        model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        model.joint("left_knee_joint").range[:] = [.01, 2.]
        verify_robot_model(model)

    def test_rejects_changes_to_robot_dynamics_or_contact_geometry(self):
        for modification, field in [("mass", "body_mass"), ("damping", "dof_damping"), ("foot", "geom_size"),
                                    ("collision", "geom_contype"), ("widen", "widens")]:
            with self.subTest(modification=modification):
                model = copy.copy(_reference())
                knee = model.joint("left_knee_joint").id
                foot = model.body("left_ankle_roll_link").id
                contact = np.flatnonzero((model.geom_bodyid == foot) & (model.geom_contype != 0))[0]
                if modification == "mass":
                    model.body_mass[foot] *= 2
                elif modification == "damping":
                    model.dof_damping[model.jnt_dofadr[knee]] += .1
                elif modification == "foot":
                    model.geom_size[contact, 0] *= 2
                elif modification == "collision":
                    model.geom_contype[contact] = 2
                else:
                    model.jnt_range[knee, 1] += .1
                with self.assertRaisesRegex(ValueError, field):
                    verify_robot_model(model)
