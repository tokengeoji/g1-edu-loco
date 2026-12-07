# Author: Codex (IIC)
"""Run the published Unitree G1 controller against the simulated HG motors."""
import os
from pathlib import Path
import pty
import queue
import re
import subprocess
import threading
import time

import mujoco
import numpy as np
import yaml

from public_dds import PublicDDS


ROBOT = Path("/opt/unitree_rl_lab/deploy/robots/g1_29dof")
NATIVE_IDS = {"Passive": 1, "FixStand": 2, "Velocity": 3}
SPORT_STATES = {1: "Passive", 4: "FixStand", 501: "Velocity", 802: "FixStand"}
# Unitree WirelessController button bits; joy axes are supplied by PublicDDS.
TO_PASSIVE = (1 << 5) | (1 << 9)     # LT + B
TO_FIXSTAND = (1 << 5) | (1 << 12)   # LT + D-pad up
TO_VELOCITY = (1 << 0) | (1 << 10)   # RB + X


class PublicWorld:
    def __init__(self, scene):
        self.model = model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(model)
        if model.nu != 29 or model.nv != 35 or model.nq != 36:
            raise ValueError("Expected the official floating-base G1 29-DoF model")
        # Unitree's g1_29dof.xml has one torque motor per SDK index.
        from g1stairs.monitoring.telemetry import JOINT_NAMES
        self.motors = np.array([model.actuator(name).id for name in JOINT_NAMES])
        joints = model.actuator_trnid[self.motors, 0]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        self.quat = self.data.sensor("imu_quat").data
        self.gyro = self.data.sensor("imu_gyro").data
        self.acc = self.data.sensor("imu_acc").data
        self.pelvis = model.body("pelvis").id
        feet = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
        self.foot_spheres = np.flatnonzero(np.isin(model.geom_bodyid, feet) &
                                            (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
        self.floor = model.geom("floor").id
        with (ROBOT / "config/config.yaml").open() as stream:
            fixstand = yaml.safe_load(stream)["FSM"]["FixStand"]
        self.initial_pose = fixstand["qs"][-1]
        self.stand_duration = fixstand["ts"][-1]
        with (ROBOT / "config/policy/velocity/v0/params/deploy.yaml").open() as stream:
            ranges = yaml.safe_load(stream)["commands"]["base_velocity"]["ranges"]
        self.limits = np.array([ranges[k] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")])
        self.period = model.opt.timestep
        self.epoch_ns = time.time_ns()
        self.command = np.zeros(3)
        self.process = None
        self.bridge = PublicDDS()
        try:
            self.reset()
        except BaseException:
            self.close()
            raise

    def _start_controller(self):
        # The stock program opens a keyboard reader at startup. Give it a private
        # terminal so it can sleep normally without consuming the operator's keys.
        self.master, slave = pty.openpty()
        try:
            self.process = subprocess.Popen(
                ["stdbuf", "-oL", "-eL", str(ROBOT / "bin/g1_ctrl"), "--network", "lo"],
                stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", start_new_session=True)
        except BaseException:
            os.close(self.master)
            raise
        finally:
            os.close(slave)
        self.transitions = queue.SimpleQueue()
        self.logs = threading.Thread(target=self._read_logs, args=(self.process, self.transitions),
                                     name="g1_ctrl-log", daemon=True)
        self.logs.start()

    @staticmethod
    def _read_logs(process, transitions):
        with process.stdout as stream:
            for line in stream:
                print(line.rstrip(), flush=True)
                match = re.search(r"FSM: (?:Start |Change state from \w+ to )(\w+)", line)
                if match:
                    transitions.put(match.group(1))

    def _stop_controller(self):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            os.close(self.master)
            self.logs.join()
            self.process = None

    def close(self):
        self._stop_controller()
        self.bridge.close()

    def reset(self):
        self._stop_controller()
        model, data = self.model, self.data
        elapsed = data.time
        mujoco.mj_resetData(model, data)
        data.time = elapsed
        data.qpos[self.q] = self.initial_pose
        mujoco.mj_forward(model, data)
        if self.foot_spheres.size:
            soles = data.geom_xpos[self.foot_spheres, 2] - model.geom_size[self.foot_spheres, 0]
            data.qpos[2] += data.geom_xpos[self.floor, 2] - soles.min()
            mujoco.mj_forward(model, data)
        self.command.fill(0)
        self.command_deadline = 0
        self.target = 4
        self.stand_id = 4
        self.native_state = None
        self.entered = time.monotonic()
        self.transition_deadline = self.entered + 40
        self.startup_support = True
        self.buttons = 0
        self.mode_button = 0
        self.retry_button_at = 0
        self.pulse_ends = 0
        self.last_motor = None
        self._start_controller()

    @property
    def fsm_id(self):
        if self.native_state == "Velocity":
            return 501
        return {"FixStand": self.stand_id, "Passive": 1}.get(self.native_state, 0)

    @property
    def waiting_for_walk(self):
        return (self.startup_support and self.target in (4, 802) and self.native_state == "FixStand"
                and self.last_motor is not None and bool(np.any(self.last_motor[2]))
                and time.monotonic() - self.entered >= self.stand_duration)

    def _update_state(self, now):
        while not self.transitions.empty():
            state = self.transitions.get()
            if state not in NATIVE_IDS:
                raise RuntimeError("Unexpected g1_ctrl state " + state)
            if (self.native_state == "Velocity" and state == "Passive"
                    and self.target == 501 and self.mode_button != TO_PASSIVE):
                # The official controller's tilt check can take this transition.
                self.target = 1
                self.command.fill(0)
            self.native_state = state
            self.entered = now
            self.buttons = self.mode_button = 0
            self.retry_button_at = now + .05
        if self.process.poll() is not None:
            raise RuntimeError(f"Unitree g1_ctrl exited with code {self.process.returncode}")
        if self.transition_deadline is not None and now >= self.transition_deadline:
            raise RuntimeError(f"Timed out waiting for g1_ctrl {SPORT_STATES[self.target]} "
                               f"(last state: {self.native_state})")
        if not self.native_state:
            return
        target = SPORT_STATES[self.target]
        if self.native_state == target:
            self.buttons = self.mode_button = 0
            if target == "FixStand":
                self.stand_id = self.target
            return
        if self.native_state == "Passive":
            button = TO_FIXSTAND
        elif self.native_state == "FixStand" and target == "Velocity":
            if self.startup_support and now - self.entered < self.stand_duration:
                return
            button = TO_VELOCITY
        else:
            button = TO_PASSIVE
        if self.mode_button != button or now >= self.retry_button_at:
            self.mode_button = button
            self.pulse_ends = now + .14
            self.retry_button_at = now + .24
        # The SDK filters LT as an analog trigger before testing its pressed
        # threshold. Hold the modifier before the Up/B/X on_pressed edge.
        modifier = button & ((1 << 5) | (1 << 0))
        if now < self.pulse_ends - .07:
            self.buttons = modifier
        elif now < self.pulse_ends:
            self.buttons = button
        else:
            self.buttons = 0

    def set_fsm(self, fsm_id):
        if fsm_id == 500:
            # The field unit acknowledged this request and kept its previous FSM.
            self.command.fill(0)
            return
        if fsm_id not in SPORT_STATES:
            raise ValueError("The published controller supports Passive, FixStand and Velocity")
        if fsm_id != 1 and (self.data.xmat[self.pelvis, 8] < .55 or self.data.qpos[2] < .4):
            raise ValueError("The robot has fallen. Use g1-sim reset to set it upright")
        self.command.fill(0)
        if self.target != fsm_id:
            self.transition_deadline = time.monotonic() + 40
        self.target = fsm_id
        if fsm_id in (4, 802) and self.native_state == "FixStand":
            self.stand_id = fsm_id
        if fsm_id == 802 and not self.startup_support:
            # g1_ctrl can only leave Velocity via Passive. Use the simulator's
            # standing support throughout this stationary replay and handoff.
            self.startup_support = True
            self.data.qvel.fill(0)
            self.data.qacc_warmstart.fill(0)
            mujoco.mj_forward(self.model, self.data)

    def set_balance(self, mode):
        raise ValueError("The published controller does not implement SetBalanceMode")

    def move(self, velocity, duration=1.0):
        values = np.asarray(velocity, dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all() or not np.isfinite(duration) or duration <= 0:
            raise ValueError("Expected three finite velocities and a positive duration")
        if values.any():
            walking = self.fsm_id == self.target == 501 and not self.startup_support
            stationary_run = self.fsm_id == self.target == 802
            if not (walking or stationary_run):
                raise ValueError("Select 8 then Enter and check FSM 501 before walking")
        self.command[:] = values
        self.command_deadline = time.monotonic() + duration

    @property
    def controller_command(self):
        if self.fsm_id == self.target == 501 and not self.startup_support:
            return self.command
        return (0., 0., 0.)

    def step(self):
        model, data = self.model, self.data
        now = time.monotonic()
        self._update_state(now)
        self.bridge.publish(data.time, data.qpos[self.q], data.qvel[self.v],
                            data.qfrc_actuator[self.v], self.quat, self.gyro, self.acc,
                            self.buttons, *self.controller_command)
        self.last_motor = self.bridge.read()
        if self.last_motor is None:
            data.ctrl.fill(0)
        else:
            q, dq, kp, kd, tau = self.last_motor
            # Unitree MuJoCo SDK bridge torque law; MJCF motor limits remain active.
            data.ctrl[self.motors] = tau + kp * (q - data.qpos[self.q]) + kd * (dq - data.qvel[self.v])
            if self.target == 501 and self.native_state == "Velocity" and now - self.entered >= .08 and np.any(kp):
                self.startup_support = False
            if self.target == 1 and self.native_state == "Passive" and not np.any(kp):
                self.startup_support = False
            if self.waiting_for_walk or (not self.startup_support and self.native_state == SPORT_STATES[self.target]):
                self.transition_deadline = None
        if self.startup_support:
            # Equivalent to an operator supporting the robot while enabling the
            # controller. Published motor feedback remains live at each tick.
            data.time += self.period
        else:
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

    def status(self):
        return {"time_s": round(self.data.time, 3), "pelvis_xyz_m": self.data.qpos[:3].tolist(),
                "command": self.command.tolist(), "actuators": self.model.nu, "controller": "g1_ctrl",
                "limited_command_target": np.clip(self.controller_command, self.limits[:, 0], self.limits[:, 1]).tolist(),
                "fsm_id": self.fsm_id, "fsm_mode": int(self.native_state == "Velocity"),
                "native_state": self.native_state, "native_fsm_id": NATIVE_IDS.get(self.native_state),
                "startup_support": self.startup_support, "waiting_for_walk": self.waiting_for_walk,
                "waist_q_rad": self.data.qpos[self.q[12:15]].tolist(),
                "waist_target_rad": None if self.last_motor is None else self.last_motor[0][12:15].tolist()}

    def lowstate(self):
        data = self.data
        return {"time_s": data.time, "stamp_ns": self.epoch_ns + round(data.time * 1e9),
                "fsm_id": self.fsm_id, "fsm_mode": int(self.native_state == "Velocity"),
                "q": data.qpos[self.q].tolist(), "dq": data.qvel[self.v].tolist(),
                "tau": data.qfrc_actuator[self.v].tolist(), "quaternion": self.quat.tolist(),
                "gyroscope": self.gyro.tolist(), "accelerometer": self.acc.tolist(),
                "pelvis_xyz_m": data.qpos[:3].tolist(), "velocity_world_m_s": data.qvel[:3].tolist(),
                "yaw_speed_rad_s": float(data.xmat[self.pelvis].reshape(3, 3)[2] @ self.gyro)}
