# Author: Codex (IIC)
"""Record actuator, kinematic and contact evidence without writing to the live simulator."""
import csv
import json

import mujoco
import numpy as np

from simulation.mujoco.terrain_scene import continuous_height_at, descent_height_at


STEP_FIELDS = {
    "inference_id": (np.int32, ()), "accepted": (bool, ()),
    "time_pre_s": (float, ()), "time_post_s": (float, ()),
    "q_pre_rad": (float, (29,)), "q_post_rad": (float, (29,)),
    "dq_pre_rad_s": (float, (29,)), "dq_post_rad_s": (float, (29,)),
    "torque_requested_nm": (float, (29,)), "torque_applied_nm": (float, (29,)),
    "torque_actual_nm": (float, (29,)), "position_margin_rad": (float, (29,)),
    "velocity_margin_rad_s": (float, (29,)), "torque_margin_nm": (float, (29,)),
    "body_xyz_m": (float, (3, 3)), "body_quat_wxyz": (float, (3, 4)),
    "body_twist_world": (float, (3, 6)), "foot_clearance_m": (float, (2,)),
    "foot_contact": (bool, (2,)), "foot_loaded_top": (bool, (2,)),
}
CONTACT_FIELDS = {
    "contact_step": (np.int32, ()), "contact_id": (np.int32, ()),
    "contact_geom": (np.int32, (2,)), "contact_pos_m": (float, (3,)),
    "contact_frame_world": (float, (3, 3)), "contact_dist_m": (float, ()),
    "contact_wrench_local": (float, (6,)), "contact_foot": (np.int8, ()),
    "contact_terrain_geom": (np.int32, ()), "contact_top": (bool, ()),
    "contact_slip_speed_m_s": (float, ()), "contact_friction_slide": (float, ()),
}
INTERVAL_FIELDS = (
    "episode_id", "foot", "terrain_geom", "face", "start_step", "end_step_inclusive",
    "start_sim_s", "end_sim_s_exclusive", "duration_s", "loaded_top_duration_s",
    "max_simultaneous_points", "peak_sum_normal_force_n", "normal_impulse_proxy_ns",
    "max_tangential_speed_m_s", "loaded_tangential_path_proxy_m",
)


def _append(columns, **values):
    for name, value in values.items():
        columns[name].append(value)


def _arrays(values, spec):
    return {key: np.asarray(values[key], dtype=dtype).reshape((-1,) + shape)
            for key, (dtype, shape) in spec.items()}


class PhysicsTrace:
    def __init__(self, robot):
        model = self.model = robot.model
        self.scratch = mujoco.MjData(model)
        self.steps = {k: [] for k in STEP_FIELDS}
        self.contacts = {k: [] for k in CONTACT_FIELDS}
        self.rows = []
        self.intervals = {}
        self.rejected = None
        self.names = tuple(robot.audit.names)
        self.bodies = np.asarray([robot.torso, *robot.feet])
        self.joint_bounds = robot.limits
        self.terrain = robot.truth
        self.geom_names = [model.geom(i).name or "" for i in range(model.ngeom)]
        self.sole = [np.flatnonzero((model.geom_bodyid == body) &
                                    ((model.geom_contype | model.geom_conaffinity) != 0))
                     for body in robot.feet]
        if any(len(ids) != 4 or np.any(model.geom_type[ids] != mujoco.mjtGeom.mjGEOM_SPHERE)
               for ids in self.sole):
            raise ValueError("Foot clearance requires the verified four Unitree collision spheres on each foot")
        self.foot_for_geom = {int(geom): side for side, ids in enumerate(self.sole) for geom in ids}
        self.surfaces = {i for i, n in enumerate(self.geom_names) if n in ("iic_floor", "iic_landing", "iic_ramp", "iic_upper_approach", "iic_approach", "iic_upper_platform")
                         or n.startswith(("iic_tread_", "iic_down_tread_"))}

    def _kinematics(self, live):
        m, d = self.model, self.scratch
        d.qpos[:] = live.qpos
        d.qvel[:] = live.qvel
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        # mj_comVel uses cdof from mj_comPos. Evaluate world twists at the link origins.
        mujoco.mj_comVel(m, d)
        twists = np.empty((3, 6))
        for i, body in enumerate(self.bodies):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, int(body), twists[i], 0)
        return d.xpos[self.bodies], d.xquat[self.bodies], twists

    def begin(self, robot):
        live = robot.data
        self.time_pre = float(live.time)
        self.q_pre = live.qpos[robot.qidx]
        self.dq_pre = live.qvel[robot.vidx]
        self.pre_xyz, _, self.pre_twists = self._kinematics(live)

    def _clearance(self):
        cfg = self.terrain
        ids = np.asarray(self.sole)
        points = self.scratch.geom_xpos[ids]
        x, y, z = points.transpose(2, 0, 1)
        height = np.full_like(x, cfg["ground_z_m"])
        if cfg["terrain"] == "stairs_down":
            height = descent_height_at(cfg, x, y)
        elif cfg["terrain"] == "stairs_up_down":
            height = continuous_height_at(cfg, x, y)
        elif cfg["terrain"] != "flat":
            dx = x - cfg["start_x_m"]
            inside = (dx >= 0.) & (x <= cfg["landing_end_x_m"]) & (np.abs(y) <= cfg["width_m"] / 2.)
            if cfg["terrain"] == "stairs":
                step = np.minimum(np.floor(dx / cfg["going_m"]) + 1, cfg["step_count"])
                height[inside] += step[inside] * cfg["riser_height_m"]
            else:
                height[inside] += np.minimum(dx[inside] * np.tan(np.radians(cfg["angle_deg"])), cfg["landing_z_m"])
        return np.min(z - self.model.geom_size[ids, 0] - height, axis=1)

    def _solver_contacts(self, live, step, accepted, t1):
        # mj_step left the solver's contacts, frames and force multipliers at the pre-step pose.
        grouped = {}
        touched = np.zeros(2, bool)
        loaded = np.zeros(2, bool)
        wrench = np.empty(6)
        for index, contact in enumerate(live.contact):
            g0, g1 = map(int, contact.geom)
            frame = contact.frame.reshape(3, 3).copy()
            point = contact.pos.copy()
            mujoco.mj_contactForce(self.model, live, index, wrench)
            foot, surface = self.foot_for_geom.get(g0, -1), g1
            normal = -frame[0]
            if foot == -1:
                foot, surface = self.foot_for_geom.get(g1, -1), g0
                normal = frame[0]
            top = False
            speed = np.nan
            if surface in self.surfaces and foot >= 0:
                top = bool(normal[2] >= .95)
                twist = self.pre_twists[foot + 1]
                v = twist[3:] + np.cross(twist[:3], point - self.pre_xyz[foot + 1])
                speed = float(np.linalg.norm(v - np.dot(v, normal) * normal))
                if contact.dist <= 0:
                    touched[foot] = True
                    loaded[foot] |= top and wrench[0] > 0
                    aggregate = grouped.setdefault((foot, surface, top), [0, 0., 0.])
                    aggregate[0] += 1
                    aggregate[1] += max(float(wrench[0]), 0.)
                    aggregate[2] = max(speed, aggregate[2])
            else:
                surface = -1
            _append(self.contacts, contact_step=step, contact_id=index, contact_geom=(g0, g1),
                    contact_pos_m=point, contact_frame_world=frame, contact_dist_m=float(contact.dist),
                    contact_wrench_local=wrench.copy(), contact_foot=foot, contact_terrain_geom=surface,
                    contact_top=top, contact_slip_speed_m_s=speed,
                    contact_friction_slide=float(contact.friction[0]))
        if accepted:
            self._intervals(grouped, step, self.time_pre, t1)
        return touched, loaded

    def _intervals(self, contacts, step, t0, t1):
        for key in self.intervals.keys() - contacts.keys():
            self.rows.append(self.intervals.pop(key))
        for key, (count, force, speed) in contacts.items():
            foot, surface, top = key
            row = self.intervals.get(key)
            if row is None:
                row = dict(foot=("left", "right")[foot], terrain_geom=self.geom_names[surface],
                           face="top" if top else "side_or_edge", start_step=step, start_sim_s=t0,
                           max_simultaneous_points=0, peak_sum_normal_force_n=0., normal_impulse_proxy_ns=0.,
                           loaded_top_duration_s=0., max_tangential_speed_m_s=0., loaded_tangential_path_proxy_m=0.)
                self.intervals[key] = row
            dt = t1 - t0
            row.update(end_step_inclusive=step, end_sim_s_exclusive=t1, duration_s=t1 - row["start_sim_s"],
                       max_simultaneous_points=max(row["max_simultaneous_points"], count),
                       peak_sum_normal_force_n=max(row["peak_sum_normal_force_n"], force),
                       max_tangential_speed_m_s=max(row["max_tangential_speed_m_s"], speed))
            row["normal_impulse_proxy_ns"] += force * dt
            if force > 0:
                row["loaded_tangential_path_proxy_m"] += speed * dt
                if top:
                    row["loaded_top_duration_s"] += dt

    def finish(self, robot, effort, applied_effort, accepted, inference_id):
        live, limits = robot.data, self.joint_bounds
        step = len(self.steps["accepted"])
        t1 = float(live.time)
        q, dq = live.qpos[robot.qidx], live.qvel[robot.vidx]
        torque = live.qfrc_actuator[robot.vidx]
        touched, loaded = self._solver_contacts(live, step, accepted, t1)
        xyz, quat, twists = self._kinematics(live)
        margin = np.minimum(q - limits.lower, limits.upper - q)
        _append(self.steps, inference_id=inference_id, accepted=bool(accepted), time_pre_s=self.time_pre,
                time_post_s=t1, q_pre_rad=self.q_pre, dq_pre_rad_s=self.dq_pre, q_post_rad=q, dq_post_rad_s=dq,
                torque_requested_nm=effort.copy(), torque_applied_nm=applied_effort.copy(), torque_actual_nm=torque,
                position_margin_rad=margin, velocity_margin_rad_s=limits.velocity - np.abs(dq),
                torque_margin_nm=limits.effort - np.abs(torque), body_xyz_m=xyz, body_quat_wxyz=quat,
                body_twist_world=twists, foot_clearance_m=self._clearance(),
                foot_contact=touched, foot_loaded_top=loaded)
        if not accepted:
            failures = []
            for field, values, low, high in (("q_post_rad", q, limits.lower, limits.upper),
                                              ("dq_post_rad_s", dq, -limits.velocity, limits.velocity),
                                              ("torque_actual_nm", torque, -limits.effort, limits.effort)):
                for j in np.flatnonzero(~np.isfinite(values) | (values < low) | (values > high)):
                    v = float(values[j])
                    failures.append(dict(field=field, joint=self.names[j], index=int(j),
                                         value=v if np.isfinite(v) else None, lower=float(low[j]), upper=float(high[j]),
                                         excess=float(max(low[j]-v, v-high[j])) if np.isfinite(v) else None))
            self.rejected = dict(accepted=False, phase="state_after_integration", physics_step=step,
                                 inference_id=int(inference_id), last_accepted_sim_s=self.time_pre,
                                 candidate_sim_s=t1, violations=failures)

    def write(self, output):
        episode_id = output.name
        data = _arrays(self.steps, STEP_FIELDS)
        data.update(_arrays(self.contacts, CONTACT_FIELDS))
        # Arrays are self-describing even when no action was requested.
        ids = np.asarray(self.sole)
        np.savez_compressed(output / "physics_steps.npz", episode_id=episode_id,
                            physics_step=np.arange(len(self.steps["accepted"]), dtype=np.int32),
                            joint_names=self.names, geom_names=self.geom_names,
                            body_names=[self.model.body(int(b)).name for b in self.bodies],
                            sole_local_pos_m=self.model.geom_pos[ids],
                            sole_radius_m=self.model.geom_size[ids, 0],
                            **data)
        with (output / "contacts.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=INTERVAL_FIELDS)
            writer.writeheader()
            for row in sorted(self.rows + list(self.intervals.values()), key=lambda r: (r["start_step"], r["foot"], r["terrain_geom"])):
                writer.writerow(dict(episode_id=episode_id, **row))
        if self.rejected is not None:
            with (output / "rejected_step.json").open("x") as f:
                json.dump(dict(episode_id=episode_id, **self.rejected), f, indent=2, allow_nan=False)
                f.write("\n")
