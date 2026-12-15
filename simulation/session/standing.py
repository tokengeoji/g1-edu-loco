# Author: Codex (IIC)
"""Double-support standing controller for the free-base Unitree RL Gym G1 model."""

import mujoco
import numpy as np


class StandingController:
    # Allow the walking policy to brake before taking over a moving robot.
    BRAKE_MIN_S = 0.20
    CAPTURE_SPEED_M_S = 0.09

    def __init__(self, model, data, rest):
        self.model = model
        self.data = data
        self.rest = np.asarray(rest, dtype=np.float64).copy()
        if (model.nu, model.nq, model.nv, self.rest.shape) != (12, 19, 18, (12,)):
            raise ValueError("StandingController requires the Unitree RL Gym 12-joint G1")
        self.pelvis = model.body("pelvis").id
        # Joint order is [hip pitch, roll, yaw, knee, ankle pitch, ankle roll] per leg.
        # Stance gains were tuned on a flat floor with the published joint torque limits.
        self.kp = np.tile([300, 300, 300, 450, 120, 120], 2)
        self.kd = 1.5 * np.sqrt(3.0) * np.tile([2, 2, 2, 4, 2, 2], 2)
        self.substeps = round(0.02 / model.opt.timestep)
        if self.substeps < 1 or not np.isclose(self.substeps * model.opt.timestep, 0.02):
            raise ValueError("Expected a physics timestep that divides the 20 ms control period")
        self.feedforward = self._neutral_torques()

    def _neutral_torques(self):
        # Evaluate the static double-support equilibrium on separate reference data.
        # Each foot carries half the weight. The support line passes through the
        # COM in the sagittal plane. The live feet still interact with MuJoCo contacts.
        ref = mujoco.MjData(self.model)
        ref.qpos[7:] = self.rest
        mujoco.mj_forward(self.model, ref)
        torques = ref.qfrc_bias[6:].copy()
        weight = -self.model.opt.gravity[2] * self.model.body_subtreemass[self.pelvis]
        jacobian = np.empty((3, self.model.nv))
        for side in ("left", "right"):
            foot = self.model.body(f"{side}_ankle_roll_link").id
            support = ref.xpos[foot].copy()
            support[0] = ref.subtree_com[self.pelvis, 0]
            support[2] = 0.0
            mujoco.mj_jac(self.model, ref, jacobian, None, support, foot)
            torques -= jacobian[2, 6:] * (weight / 2)
        return torques

    def step(self):
        """Advance 20 ms using only the model's twelve joint actuators."""
        data = self.data
        for _ in range(self.substeps):
            rotation = data.xmat[self.pelvis].reshape(3, 3)
            body_velocity = rotation.T @ data.qvel[:3]
            data.ctrl[:] = (self.kp * (self.rest - data.qpos[7:])
                            - self.kd * data.qvel[6:] + self.feedforward)
            # Stabilize tilt through ankle torque. Free-joint angular rates are
            # body-local; translation is converted from world to body coordinates.
            pitch = -65.0 * rotation[2, 0] + 8.0 * body_velocity[0] + 3.0 * data.qvel[4]
            roll = 65.0 * rotation[2, 1] - 8.0 * body_velocity[1] + 3.0 * data.qvel[3]
            data.ctrl[4::6] += pitch
            data.ctrl[5::6] += roll
            mujoco.mj_step(self.model, data)
