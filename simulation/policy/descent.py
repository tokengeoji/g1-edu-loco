# Author: Codex (IIC)
"""Read accepted descent solver contacts and count ordered, alternating supports."""
import mujoco
import numpy as np


class DescentProgress:
    def __init__(self, model, terrain, feet):
        levels = terrain["step_count"]
        self.level_for_geom = np.full(model.ngeom, -1, dtype=int)
        for i in range(levels):
            self.level_for_geom[model.geom(f"iic_tread_{i + 1}").id] = i
        self.level_for_geom[model.geom("iic_landing").id] = levels - 1
        self.floor = model.geom("iic_floor").id
        self.foot_for_geom = np.full(model.ngeom, -1, dtype=int)
        for side, body in enumerate(feet):
            self.foot_for_geom[model.geom_bodyid == body] = side
        self.threshold_n = .10 * float(model.body_mass.sum()) * np.linalg.norm(model.opt.gravity)
        self.min_steps = round(.040 / model.opt.timestep)
        self.consecutive = np.zeros((levels, 2), dtype=int)
        self.completed = np.zeros((levels, 2), dtype=bool)
        self.floor_contact_s = None

    def record_support(self, force):
        # A predecessor must already have qualified on a previous accepted interval.
        eligible = np.ones_like(self.completed)
        eligible[1:] = self.completed[:-1, ::-1]
        self.consecutive = np.where(eligible & (force >= self.threshold_n), self.consecutive + 1, 0)
        self.completed |= self.consecutive >= self.min_steps

    def observe(self, model, data):
        # mj_step contacts/forces describe the solver at the start of this accepted interval.
        force = np.zeros_like(self.consecutive, dtype=float)
        wrench = np.empty(6)
        for idx, contact in enumerate(data.contact):
            g0, g1 = contact.geom
            foot, surface, normal_z = self.foot_for_geom[g1], g0, contact.frame[2]
            if foot < 0:
                foot, surface, normal_z = self.foot_for_geom[g0], g1, -normal_z
            if foot < 0 or normal_z < .95 or contact.dist > 0:
                continue
            level = self.level_for_geom[surface]
            if level < 0 and surface != self.floor:
                continue
            mujoco.mj_contactForce(model, data, idx, wrench)
            if wrench[0] <= 0:
                continue
            if surface == self.floor:
                self.floor_contact_s = float(data.time - model.opt.timestep)
            else:
                force[level, foot] += wrench[0]
        self.record_support(force)

    @property
    def ordered_levels(self):
        return int(self.completed.any(axis=1).sum())
