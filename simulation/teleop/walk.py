#!/usr/bin/env python3
# Authors: Unitree Robotics (G1 Sim2Sim policy loop), Codex (IIC keyboard, logging and smoke run).
# Unitree portions are BSD-3-Clause. See UNITREE-LICENSE.
"""Run Unitree's released 12-actuator G1 policy in a local MuJoCo process."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import select
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from g1_teleop.__main__ import TerminalKeys, keyboard_terminal
from g1_teleop.control import MAX_STRAIGHT_SPEED, PULSE_SECONDS, SPEED_FACTORS, VELOCITY

HELP = """[평지 보행 시뮬레이션] 이 터미널에 키를 입력하세요.
u i o   전진 좌회전 / 전진 / 전진 우회전
j k l   좌회전 / 정지 / 우회전
m , .   후진 우회전 / 후진 / 후진 좌회전
↑↓ 전후진 · ←→ 회전 · Shift+J/L 옆걸음 · k/Space 정지
q/z 전체 배율 · w/x 선속도 · e/c 회전속도 · +/- 전체 배율
키 반복 입력이 1초간 없으면 목표 속도 0 · ? 도움말 · Ctrl+C 종료
제어기는 Unitree RL Gym 평지 정책 1종입니다. 501/802 모드 전환은 실기체 기능입니다."""


class KeyboardCommand:
    def __init__(self):
        self.velocity = (0.0, 0.0, 0.0)
        self.active_key = None
        self.deadline = 0.0
        self.linear_scale = 1.0
        self.turn_scale = 1.0

    def stop(self):
        self.velocity = (0.0, 0.0, 0.0)
        self.active_key = None
        self.deadline = 0.0

    def expire(self, now):
        if self.active_key and now >= self.deadline:
            self.stop()
            return True
        return False

    def handle(self, key, now):
        if key in VELOCITY:
            vx, vy, wz = VELOCITY[key]
            vx *= self.linear_scale
            if vy == 0 and wz == 0:
                vx = math.copysign(min(abs(vx), MAX_STRAIGHT_SPEED), vx)
            self.velocity = (vx, vy * self.linear_scale, wz * self.turn_scale)
            self.active_key = key
            self.deadline = now + PULSE_SECONDS
            return "목표 vx={:.2f} vy={:.2f} m/s yaw={:.2f} rad/s".format(*self.velocity)
        if key in ("k", "K", " ", "\x1b"):
            self.stop()
            return "목표 속도 0"
        if key in SPEED_FACTORS or key in ("+", "-", "="):
            if key in SPEED_FACTORS:
                linear, turn = SPEED_FACTORS[key]
                self.linear_scale *= linear
                self.turn_scale *= turn
            else:
                delta = -0.25 if key == "-" else 0.25
                self.linear_scale += delta
                self.turn_scale += delta
            self.linear_scale = max(0.5, min(2.0, self.linear_scale))
            self.turn_scale = max(0.5, min(2.0, self.turn_scale))
            return f"다음 입력에 적용 · 선속도 {self.linear_scale:.2f}배 · 회전 {self.turn_scale:.2f}배"
        if key == "?":
            return HELP
        return "평지 정책 사용 중 · ? 키 안내"


class G1Walk:
    """Same policy inputs, gains, action conversion and timing as upstream g1.yaml."""

    def __init__(self, unitree_root):
        import mujoco
        import numpy as np
        import torch
        import yaml

        deploy = unitree_root / "deploy" / "deploy_mujoco"
        sys.path.insert(0, str(unitree_root))
        sys.path.insert(0, str(deploy))
        from deploy_mujoco import get_gravity_orientation, pd_control

        with (deploy / "configs" / "g1.yaml").open() as stream:
            self.config = yaml.safe_load(stream)

        def asset(name):
            return self.config[name].replace("{LEGGED_GYM_ROOT_DIR}", str(unitree_root))

        self.np, self.mujoco, self.torch = np, mujoco, torch
        self.gravity, self.pd = get_gravity_orientation, pd_control
        self.model = mujoco.MjModel.from_xml_path(asset("xml_path"))
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = self.config["simulation_dt"]
        torch.set_num_threads(1)  # Single small CPU policy on the interactive physics thread.
        self.policy = torch.jit.load(asset("policy_path"), map_location="cpu").eval()
        self.kp, self.kd, self.rest, self.cmd_scale = (
            np.array(self.config[key], dtype=np.float32)
            for key in ("kps", "kds", "default_angles", "cmd_scale")
        )
        self.action = np.zeros(self.config["num_actions"], dtype=np.float32)
        self.obs = np.zeros(self.config["num_obs"], dtype=np.float32)
        self.target = self.rest.copy()
        self.counter = 0

    def step(self, velocity):
        d, cfg, np = self.data, self.config, self.np
        d.ctrl[:] = self.pd(self.target, d.qpos[7:], self.kp, 0, d.qvel[6:], self.kd)
        self.mujoco.mj_step(self.model, d)
        self.counter += 1
        if self.counter % cfg["control_decimation"]:
            return
        phase = (self.counter * cfg["simulation_dt"] % 0.8) / 0.8
        self.obs[:3] = d.qvel[3:6] * cfg["ang_vel_scale"]
        self.obs[3:6] = self.gravity(d.qpos[3:7])
        self.obs[6:9] = velocity * self.cmd_scale
        self.obs[9:21] = (d.qpos[7:] - self.rest) * cfg["dof_pos_scale"]
        self.obs[21:33] = d.qvel[6:] * cfg["dof_vel_scale"]
        self.obs[33:45] = self.action
        self.obs[45:] = np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)
        with self.torch.inference_mode():
            self.action = self.policy(self.torch.from_numpy(self.obs)[None]).numpy().reshape(-1)
        self.target = self.action * cfg["action_scale"] + self.rest


def smoke(walk, recorder):
    """Drive exactly the interactive key mapper with a deterministic simulation clock."""
    cmd = KeyboardCommand()
    phase_dx = {}
    min_z = float("inf")
    # Include a full second without repeats after the reverse command.
    for phase, seconds, key in (("settle", 2, None), ("forward", 4, "i"), ("stop", 2, "k"),
                                ("backward", 4, ","), ("timeout", 2, None)):
        x0 = float(walk.data.qpos[0])
        for index in range(round(seconds / walk.model.opt.timestep)):
            now = float(walk.data.time)
            if key and index % walk.config["control_decimation"] == 0:
                cmd.handle(key, now)
            cmd.expire(now)
            walk.step(cmd.velocity)
            recorder.sample(walk.data)
            min_z = min(min_z, float(walk.data.qpos[2]))
        phase_dx[phase] = round(float(walk.data.qpos[0]) - x0, 4)
    result = {
        "base_dx_m": phase_dx,
        "min_base_z_m": round(min_z, 4),
        "simulated_seconds": round(float(walk.data.time), 3),
        "final_target_velocity": cmd.velocity,
    }
    # Regression criteria for this flat model and checkpoint, not G1 performance specifications.
    result["passed"] = bool(phase_dx["forward"] > 0.1 and phase_dx["backward"] < -0.1
                            and min_z > 0.45 and cmd.velocity == (0.0, 0.0, 0.0)
                            and walk.np.isfinite(walk.data.qpos).all())
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 1


def interactive(walk, recorder):
    import mujoco.viewer
    fd = sys.stdin.fileno()
    cmd = KeyboardCommand()
    keys = TerminalKeys()

    def stop_and_exit(_signum, _frame):
        raise KeyboardInterrupt

    with mujoco.viewer.launch_passive(walk.model, walk.data) as viewer, keyboard_terminal(fd, stop_and_exit):
        with viewer.lock():
            viewer.cam.type = walk.mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = walk.model.body("pelvis").id
            viewer.cam.distance = 2.5
        print(HELP, flush=True)
        try:
            while viewer.is_running():
                started = time.monotonic()
                if select.select([fd], [], [], 0)[0]:
                    key = keys.read_from(fd, cmd.active_key, cmd.deadline or None)
                    if key == keys.exit_key:
                        break
                    repeated = key == cmd.active_key
                    status = cmd.handle(key, time.monotonic())
                    if not repeated:
                        print(status, flush=True)
                if cmd.expire(time.monotonic()):
                    print("키 입력 만료 · 목표 속도 0", flush=True)
                walk.step(cmd.velocity)
                recorder.sample(walk.data)
                if walk.counter % walk.config["control_decimation"] == 0:
                    viewer.sync()
                time.sleep(max(0, walk.model.opt.timestep - (time.monotonic() - started)))
        except KeyboardInterrupt:
            pass
        finally:
            cmd.stop()
            # Feed zero into the last policy observation before closing the local world.
            for _ in range(walk.config["control_decimation"]):
                walk.step(cmd.velocity)
                recorder.sample(walk.data)
            print("목표 속도 0 · 시뮬레이션 종료", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unitree-root", type=Path, default=ROOT / "simulation/vendor/unitree_rl_gym")
    parser.add_argument("--smoke", action="store_true", help="headless forward/stop/reverse/timeout check")
    parser.add_argument("--run-dir", type=Path, help="new simulation run directory")
    args = parser.parse_args()
    if not args.smoke and not sys.stdin.isatty():
        parser.error("키 입력에는 터미널이 필요합니다. 자동 검증은 --smoke를 사용하세요.")
    if not (args.unitree_root / "deploy/deploy_mujoco/configs/g1.yaml").is_file():
        parser.error("Unitree RL Gym 소스가 없습니다. 먼저 simulation 설정 가이드를 실행하세요.")
    from simulation.monitoring.sim_state import SimStateRecorder
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir = args.run_dir or ROOT / "simulation/runs" / f"walk-{stamp}"
    walk = G1Walk(args.unitree_root.resolve())
    recorder = SimStateRecorder(walk.model, run_dir)
    print(f"시뮬레이션 기록 {run_dir.resolve()}", flush=True)
    try:
        return smoke(walk, recorder) if args.smoke else interactive(walk, recorder)
    finally:
        recorder.close()


if __name__ == "__main__":
    raise SystemExit(main())
