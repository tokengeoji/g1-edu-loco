# Author: Codex (IIC)
"""Run InstinctMJ play with read-only command and joint-state checks around each MJWarp step."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from simulation.mujoco.g1_hardware import G1JointLimits, G1LimitAudit


class LimitExceeded(Exception):
    """Stop the play process before returning a rejected state to the environment."""


class PlayAudit:
    def __init__(self, limits_path):
        source = limits_path.read_bytes()
        rows = json.loads(source)
        self.names = [r["joint"] for r in rows]
        if len(self.names) != 29 or len(set(self.names)) != 29:
            raise ValueError("Expected 29 unique named joint limits from g1-sim limits")
        columns = ("lower_rad", "upper_rad", "max_speed_rad_s", "max_torque_nm")
        self.limits = G1JointLimits(*(np.asarray([r[c] for r in rows], dtype=float) for c in columns))
        if (not all(np.isfinite(a).all() for a in vars(self.limits).values())
                or np.any(self.limits.lower >= self.limits.upper)
                or np.any(self.limits.velocity <= 0) or np.any(self.limits.effort <= 0)):
            raise ValueError("Invalid G1 joint limits")
        self.check = G1LimitAudit(self.names)
        self.model = None
        self.robot = None
        self.previous_request = None
        self.previous_ctrl = None
        self.min_position = np.full(29, np.inf)
        self.max_position = np.full(29, -np.inf)
        self.peak_speed = np.zeros(29)
        self.peak_torque = np.zeros(29)
        self.report = dict(limits_file_sha256=hashlib.sha256(source).hexdigest(), accepted_physics_steps=0,
                           sample_scope="Requested and delayed PD targets before integration; qpos, qvel and qfrc_actuator before and after every MJWarp step",
                           first_observation=None, last_accepted=None, rejected=None,
                           physical_robot_tested=False, stair_ascent_evaluated=False)

    def bind(self, sim):
        if sim.num_envs != 1:
            raise ValueError("This observer requires exactly one simulation environment")
        m = sim.mj_model
        ids = {}
        free = []
        for j in range(m.njnt):
            joint = m.joint(j)
            name = joint.name.rsplit("/", 1)[-1]
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                body = m.body(m.jnt_bodyid[j]).name.rsplit("/", 1)[-1]
                if body == "torso_link":
                    free.append(j)
            if name in self.names:
                if name in ids or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
                    raise ValueError(f"Expected one hinge named {name}")
                ids[name] = j
        if len(free) != 1 or set(ids) != set(self.names):
            raise ValueError("Expected the author's floating-torso model and all 29 G1 joints")
        ordered = [ids[name] for name in self.names]
        self.jids = np.array(ordered)
        actuators = {m.actuator(i).name: i for i in range(m.nu)}
        self.pos_ids = np.array([actuators[m.joint(j).name + "_pd_pos"] for j in ordered])
        self.vel_ids = np.array([actuators[m.joint(j).name + "_pd_vel"] for j in ordered])
        if m.nu != 58 or np.any(m.jnt_actgravcomp[ordered]):
            raise ValueError("Expected only the 29 pairs of authored PD servos")
        for ids in (self.pos_ids, self.vel_ids):
            if (np.any(m.actuator_trnid[ids, 0] != self.jids)
                    or np.any(m.actuator_trntype[ids] != mujoco.mjtTrn.mjTRN_JOINT)
                    or np.any(m.actuator_gear[ids] != [1, 0, 0, 0, 0, 0])
                    or np.any(m.actuator_gaintype[ids] != mujoco.mjtGain.mjGAIN_FIXED)
                    or np.any(m.actuator_biastype[ids] != mujoco.mjtBias.mjBIAS_AFFINE)
                    or np.any(m.actuator_dyntype[ids] != mujoco.mjtDyn.mjDYN_NONE)
                    or np.any(m.actuator_ctrllimited[ids]) or np.any(m.actuator_forcelimited[ids])):
                raise ValueError("Expected direct paired MuJoCo PD servos with joint-side force limiting")
        self.qadr = m.jnt_qposadr[ordered]
        self.vadr = m.jnt_dofadr[ordered]
        self.base = int(m.jnt_qposadr[free[0]])
        # In the torso-rooted author model the three waist hinges traverse
        # the physical kinematic chain in reverse, matching the lab mapping.
        self.sign = np.array([-1 if name.startswith("waist_") else 1 for name in self.names])
        self.model = m
        self.report.update(physics_dt_s=float(m.opt.timestep), joint_names=self.names,
                           template_gravity_m_s2=m.opt.gravity.tolist())

    def begin_control(self, env):
        robot = env.scene["robot"]
        if self.model is None:
            self.bind(env.sim)
            joint_order = list(robot.joint_names)
            if len(joint_order) != 29 or set(joint_order) != set(self.names):
                raise ValueError("Expected 29 named robot command columns")
            self.command_cols = [joint_order.index(name) for name in self.names]
            self.robot = robot
            self.period = float(env.step_dt)
            if not np.isfinite(self.period) or self.period <= 0:
                raise ValueError("Expected a positive policy period")
            self.report["policy_period_s"] = self.period
            terrain = env.scene.terrain
            if terrain is not None and getattr(terrain, "env_origins", None) is not None:
                t = {"origin_xyz_m": terrain.env_origins[0].detach().cpu().tolist()}
                for attr in ("terrain_levels", "terrain_types"):
                    if hasattr(terrain, attr):
                        t[attr] = int(getattr(terrain, attr)[0].item())
                generator = getattr(terrain, "terrain_generator", None)
                if generator is not None and generator.cfg.curriculum and "terrain_types" in t:
                    # MJLab curriculum generation assigns one named type to each column.
                    t["origin_tile_type"] = list(generator.cfg.sub_terrains)[t["terrain_types"]]
                    t["grid_rows_columns"] = list(generator.terrain_origins.shape[:2])
                self.report["initial_terrain"] = t
            gravity = getattr(env.sim.wp_model.opt, "gravity", None)
            if hasattr(gravity, "numpy"):
                self.report["active_gravity_m_s2"] = gravity.numpy().reshape(-1, 3)[0].tolist()
        elif robot is not self.robot or env.sim.mj_model is not self.model:
            raise RuntimeError("The active simulation robot changed")
        if int(env.episode_length_buf[0].item()) == 0:
            self.previous_request = self.previous_ctrl = None

    def check_bound(self, field, value, low, high, stamp):
        bad = np.flatnonzero(~np.isfinite(value) | (value < low) | (value > high))
        if bad.size:
            k = int(bad[0])
            sample = float(value[k]) if np.isfinite(value[k]) else None
            self.report["rejected"] = dict(phase="before_actuation", **stamp, field=field,
                                           joint=self.names[k], value=sample,
                                           lower=float(low[k]), upper=float(high[k]))
            raise LimitExceeded(f"Rejected {field} for {self.names[k]} before taking a physics step")

    def check_commands(self, sim, q, v, stamp):
        data = self.robot.data
        def target(tensor):
            return self.sign * tensor[0].detach().cpu().numpy()[self.command_cols]

        request = target(data.joint_pos_target)
        velocity = target(data.joint_vel_target)
        feedforward = target(data.joint_effort_target)
        ctrl = sim.wp_data.ctrl.numpy()[0]
        pos = self.sign * ctrl[self.pos_ids]
        vel = self.sign * ctrl[self.vel_ids]
        limits = self.limits
        self.check_bound("requested_position_rad", request, limits.lower, limits.upper, stamp)
        self.check_bound("requested_velocity_rad_s", velocity, -limits.velocity, limits.velocity, stamp)
        self.check_bound("requested_feedforward_torque_nm", feedforward, -limits.effort, limits.effort, stamp)
        self.check_bound("delayed_position_ctrl_rad", pos, limits.lower, limits.upper, stamp)
        self.check_bound("delayed_velocity_ctrl_rad_s", vel, -limits.velocity, limits.velocity, stamp)

        # The lab caps change of position setpoint over a policy interval. A delayed
        # target may arrive during any of its physics steps. Do not divide by physics_dt.
        delta = limits.velocity * self.period
        for field, current, previous in (("requested_target_delta_rad", request, self.previous_request),
                                         ("delayed_ctrl_delta_rad", pos, self.previous_ctrl)):
            self.check_bound(field, current - (q if previous is None else previous), -delta, delta, stamp)

        # These are the two built-in, unit-gear direct joint servos in BuiltinPdActuator.
        # Read runtime randomized fixed gains/affine biases and the native joint-side cap.
        # No independent torque channel enters that servo pair. Actual torque is separately
        # sampled from qfrc_actuator after integration.
        model = sim.wp_model
        gain = model.actuator_gainprm.numpy().reshape(-1, self.model.nu, 10)[0]
        bias = model.actuator_biasprm.numpy().reshape(-1, self.model.nu, 10)[0]
        native_q, native_v = self.sign * q, self.sign * v
        raw = np.zeros(len(q))
        for ids in (self.pos_ids, self.vel_ids):
            raw += gain[ids, 0] * ctrl[ids] + bias[ids, 0] + bias[ids, 1] * native_q + bias[ids, 2] * native_v
        caps = model.jnt_actfrcrange.numpy().reshape(-1, self.model.njnt, 2)[0, self.jids]
        if not np.all(np.isfinite(caps)) or np.any(caps[:, 0] > caps[:, 1]):
            raise ValueError("Invalid author joint-force range")
        torque = self.sign * np.where(self.model.jnt_actfrclimited[self.jids], np.clip(raw, caps[:, 0], caps[:, 1]), raw)
        self.check_bound("native_pd_torque_nm", torque, -limits.effort, limits.effort, stamp)
        self.previous_request, self.previous_ctrl = request.copy(), pos.copy()

    def observe(self, sim, phase):
        # Warp arrays are the active per-world state. The CPU MjData is only a template.
        d = sim.wp_data
        qpos = d.qpos.numpy()[0]
        q = self.sign * qpos[self.qadr]
        v = self.sign * d.qvel.numpy()[0, self.vadr]
        tau = self.sign * d.qfrc_actuator.numpy()[0, self.vadr]
        sim_time = float(d.time.numpy().ravel()[0])
        pose = qpos[self.base:self.base + 3]
        stamp = {"time_s": sim_time if np.isfinite(sim_time) else None,
                 "torso_xyz_m": [float(x) if np.isfinite(x) else None for x in pose]}
        if self.report["first_observation"] is None:
            self.report["first_observation"] = stamp
        if not self.check.observe(self.limits, q, v, tau):
            self.report["rejected"] = dict(phase=phase, **stamp, excursions=self.check.report())
            raise LimitExceeded("A joint sample exceeds the published G1 limits")
        self.min_position = np.minimum(self.min_position, q)
        self.max_position = np.maximum(self.max_position, q)
        self.peak_speed = np.maximum(self.peak_speed, np.abs(v))
        self.peak_torque = np.maximum(self.peak_torque, np.abs(tau))
        self.report["last_accepted"] = dict(**stamp, position_rad=q.tolist(), velocity_rad_s=v.tolist(),
                                            actuator_torque_nm=tau.tolist())
        if phase == "before_physics":
            self.check_commands(sim, q, v, stamp)

    def summary(self):
        if self.report["last_accepted"] is not None:
            self.report["accepted_motion_ranges"] = {
                "min_position_rad": self.min_position.tolist(), "max_position_rad": self.max_position.tolist(),
                "peak_abs_speed_rad_s": self.peak_speed.tolist(), "peak_abs_actuator_torque_nm": self.peak_torque.tolist(),
            }
        return self.report

    def step(self, sim, original):
        if self.robot is None or sim.mj_model is not self.model:
            raise RuntimeError("Physics step outside the observed author policy environment")
        self.observe(sim, "before_physics")
        original(sim)
        self.observe(sim, "after_physics")
        self.report["accepted_physics_steps"] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limits", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True, help="new JSON report path")
    parser.add_argument("upstream_args", nargs=argparse.REMAINDER, help="-- followed by ordinary instinct-play arguments")
    args = parser.parse_args()
    if args.upstream_args[:1] != ["--"] or len(args.upstream_args) < 2:
        parser.error("Supply -- and the original instinct-play task and flags")
    audit = PlayAudit(args.limits)
    with args.report.open("x") as output:
        try:
            from instinct_mj.scripts.instinct_rl.play import main as original_play
            from mjlab.sim.sim import Simulation
            from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

            original_step = Simulation.step
            original_control = ManagerBasedRlEnv.step

            def observed_control(env, action):
                if env.render_mode == "rgb_array" and "initial_rgb" not in audit.report:
                    # Author's existing viewer camera, once at reset before policy action.
                    # A missing frame or renderer failure must not suppress a joint check.
                    try:
                        from PIL import Image

                        rgb = env.render()
                        if rgb is None:
                            raise ValueError("Author viewer returned no RGB frame")
                        with args.report.with_name("initial.png").open("xb") as image:
                            Image.fromarray(rgb).save(image, format="PNG")
                        audit.report["initial_rgb"] = {"file": "initial.png", "phase": "before_first_policy_action"}
                    except Exception as exc:
                        audit.report["initial_rgb"] = {"error": f"{type(exc).__name__}: {exc}"}
                audit.begin_control(env)
                try:
                    return original_control(env, action)
                except LimitExceeded:
                    # The original play loop closes the renderer only when the loop finishes.
                    try:
                        env.close()
                    except Exception as exc:
                        audit.report["cleanup_error"] = f"{type(exc).__name__}: {exc}"
                    raise

            def observed_step(sim):
                audit.step(sim, original_step)

            with (patch.object(ManagerBasedRlEnv, "step", observed_control),
                  patch.object(Simulation, "step", observed_step),
                  patch.object(sys, "argv", ["instinct-play", *args.upstream_args[1:]])):
                original_play()
            if not audit.report["accepted_physics_steps"]:
                raise RuntimeError("No physics steps were observed")
            audit.report["result"] = "play_finished_within_sampled_joint_bounds"
            return 0
        except LimitExceeded as exc:
            audit.report["result"] = "stopped_at_joint_limit"
            print(f"G1 EDU 관절 한계에서 정지 · 물리 {audit.report['accepted_physics_steps']}스텝 수락 · {exc}",
                  file=sys.stderr)
            return 3
        except BaseException as exc:
            audit.report.update(result="play_interrupted", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            json.dump(audit.summary(), output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    sys.exit(main())
