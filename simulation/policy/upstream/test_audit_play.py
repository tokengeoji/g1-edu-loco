# Author: Codex (IIC)
"""Regression checks for the auditable boundary before a native MJWarp substep."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import mujoco
import numpy as np

from simulation.policy.upstream.audit_play import LimitExceeded, PlayAudit


class Array:
    def __init__(self, value):
        self.value = np.array(value)

    def numpy(self):
        return self.value

    def __getitem__(self, index):
        return Array(self.value[index])

    def detach(self):
        return self

    def cpu(self):
        return self

    def item(self):
        return self.value.item()


class AuditTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        names = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"] + [f"joint{i}" for i in range(26)]
        rows = [dict(joint=n, lower_rad=-1, upper_rad=1, max_speed_rad_s=10, max_torque_nm=20) for n in names]
        file = Path(tmp.name, "limits.json")
        file.write_text(json.dumps(rows))
        self.audit = PlayAudit(file)
        geoms = '<geom type="sphere" size="0.1" contype="0" conaffinity="0"/>'
        bodies = "".join(f'<body><joint name="{n}" armature="1" actuatorfrcrange="-30 30"/>{geoms}</body>' for n in names)
        acts = "".join(f'<position name="{n}_pd_pos" joint="{n}" kp="200"/>'
                       f'<velocity name="{n}_pd_vel" joint="{n}" kv="2"/>' for n in names)
        model = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><body name="torso_link"><freejoint/>{geoms}'
                                               f'{bodies}</body></worldbody><actuator>{acts}</actuator></mujoco>')
        model.opt.timestep = .005
        self.data = SimpleNamespace(qpos=Array(model.qpos0[None, :]), qvel=Array(np.zeros((1, model.nv))),
                                    qfrc_actuator=Array(np.zeros((1, model.nv))), time=Array([0.0]),
                                    ctrl=Array(np.zeros((1, model.nu))))
        wp_model = SimpleNamespace(opt=SimpleNamespace(gravity=Array([model.opt.gravity])),
                                   actuator_gainprm=Array(model.actuator_gainprm[None, :]),
                                   actuator_biasprm=Array(model.actuator_biasprm[None, :]),
                                   jnt_actfrcrange=Array(model.jnt_actfrcrange[None, :]))
        self.sim = SimpleNamespace(mj_model=model, wp_model=wp_model, num_envs=1, wp_data=self.data)
        self.targets = SimpleNamespace(**{f"joint_{t}_target": Array(np.zeros((1, 29))) for t in ("pos", "vel", "effort")})
        robot = SimpleNamespace(joint_names=names[::-1], data=self.targets)
        class Scene(dict):
            terrain = None
        self.env = SimpleNamespace(scene=Scene(robot=robot), sim=self.sim, step_dt=.02, episode_length_buf=Array([0]))
        self.audit.begin_control(self.env)
        self.integrate = Mock()

    def test_valid_targets_reach_native_step(self):
        self.targets.joint_pos_target.value[0, -1] = .05
        self.data.ctrl.value[0, self.audit.pos_ids[0]] = .05
        self.audit.step(self.sim, self.integrate)
        self.integrate.assert_called_once_with(self.sim)
        self.assertEqual(self.audit.report["accepted_physics_steps"], 1)
        self.assertEqual(self.audit.previous_ctrl[0], -.05)

    def test_position_and_delayed_velocity_rejected_before_integration(self):
        self.targets.joint_pos_target.value[0, -1] = 1.5
        with self.assertRaises(LimitExceeded):
            self.audit.step(self.sim, self.integrate)
        event = self.audit.report["rejected"]
        self.assertEqual((event["phase"], event["joint"], event["value"]), ("before_actuation", "waist_yaw_joint", -1.5))
        self.targets.joint_pos_target.value.fill(0)
        self.data.ctrl.value[0, self.audit.vel_ids[3]] = 10.01
        with self.assertRaises(LimitExceeded):
            self.audit.step(self.sim, self.integrate)
        self.assertEqual(self.audit.report["rejected"]["field"], "delayed_velocity_ctrl_rad_s")
        self.integrate.assert_not_called()

    def test_feedforward_target_rate_and_native_servo_torque(self):
        for name, val, field in (("effort", 21, "requested_feedforward_torque_nm"),
                                 ("pos", .21, "requested_target_delta_rad"),
                                 ("vel", np.nan, "requested_velocity_rad_s")):
            arr = getattr(self.targets, f"joint_{name}_target").value
            arr[0, -1] = val
            with self.assertRaises(LimitExceeded):
                self.audit.step(self.sim, self.integrate)
            self.assertEqual(self.audit.report["rejected"]["field"], field)
            arr.fill(0)
        self.data.ctrl.value[0, self.audit.pos_ids[0]] = .12
        with self.assertRaises(LimitExceeded):
            self.audit.step(self.sim, self.integrate)
        self.assertEqual(self.audit.report["rejected"]["field"], "native_pd_torque_nm")
        self.assertAlmostEqual(self.audit.report["rejected"]["value"], -24)
        self.integrate.assert_not_called()

    def test_native_joint_cap_and_actual_generalized_force(self):
        m = self.sim.mj_model
        j = self.audit.jids[0]
        m.jnt_actfrcrange[j] = [-20, 20]
        self.sim.wp_model.jnt_actfrcrange.value[0, j] = m.jnt_actfrcrange[j]
        self.data.ctrl.value[0, self.audit.pos_ids[0]] = .12
        def integrate(sim):
            data = mujoco.MjData(m)
            data.ctrl[:] = sim.wp_data.ctrl.value[0]
            mujoco.mj_step(m, data)
            sim.wp_data.qfrc_actuator.value[0] = data.qfrc_actuator
            sim.wp_data.qpos.value[0] = data.qpos
            sim.wp_data.qvel.value[0] = data.qvel
            sim.wp_data.time.value[0] = data.time
        self.audit.step(self.sim, integrate)
        self.assertEqual(self.audit.report["accepted_physics_steps"], 1)
        self.assertEqual(self.audit.report["last_accepted"]["actuator_torque_nm"][0], -20)

    def test_post_step_rejection_keeps_last_accepted_state(self):
        def integrate(sim):
            sim.wp_data.qfrc_actuator.value[0, self.audit.vadr[4]] = 21
            sim.wp_data.time.value[0] = .005
        with self.assertRaises(LimitExceeded):
            self.audit.step(self.sim, integrate)
        self.assertEqual(self.audit.report["rejected"]["phase"], "after_physics")
        self.assertEqual(self.audit.report["last_accepted"]["time_s"], 0.0)
        self.assertEqual(self.audit.report["accepted_physics_steps"], 0)


if __name__ == "__main__":
    unittest.main()
