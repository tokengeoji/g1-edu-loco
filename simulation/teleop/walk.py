#!/usr/bin/env python3
# Authors: Unitree Robotics (G1 Sim2Sim policy loop), Codex (IIC keyboard, logging and smoke run).
# Unitree portions are BSD-3-Clause. See UNITREE-LICENSE.
"""Run Unitree's released 12-actuator G1 policy in a local MuJoCo process."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import select
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from g1_teleop.__main__ import TerminalKeys, keyboard_terminal
from g1_teleop.control import Controller, MAX_STRAIGHT_SPEED, MODES, PULSE_SECONDS, SPEED_LIMITS, VELOCITY

HELP = """[평지 보행 시뮬레이션] 이 터미널에 키를 입력하세요.
u i o   전진 좌회전 / 전진 / 전진 우회전
j k l   좌회전 / 정지 / 우회전
m , .   후진 우회전 / 후진 / 후진 좌회전
↑↓ 전후진 · ←→ 회전 · Shift+J/L 옆걸음 · k/Space 정지
I / < 전진 / 후진 · U/O/M/> 회전 없는 대각선 이동
q/z 전체 배율 · w/x 선속도 · e/c 회전속도 · +/- 전체 배율
키 반복 입력이 1초간 없으면 목표 속도 0 · f 정책 상태 · ? 도움말 · Ctrl+C 종료
정책은 Unitree RL Gym 평지 보행입니다. 숫자/v 모드 전환과 !/@/#/$ Run 속도 상한은 실기체 기능입니다."""


class PolicyVelocity:
    """The teleop Controller's local client. Its only output is the flat policy's velocity input."""

    def __init__(self, clock):
        self.clock = clock
        self.command = (0.0, 0.0, 0.0)
        self.valid_until = 0.0

    @property
    def velocity(self):
        return self.command if self.clock() < self.valid_until else (0.0, 0.0, 0.0)

    def GetFsmId(self):
        # The shared controller requires a walking state. This is an internal permission
        # to issue local velocity commands, not a measurement or firmware simulation.
        return 0, 500

    def Move(self, vx, vy, yaw):
        return self.SetVelocity(vx, vy, yaw, PULSE_SECONDS)

    def SetVelocity(self, vx, vy, yaw, duration):
        self.command = (vx, vy, yaw)
        self.valid_until = self.clock() + duration
        return 0

    def StopMove(self):
        return self.SetVelocity(0.0, 0.0, 0.0, 0.0)


def handle_key(controller, key, received_at=None):
    if key in MODES:
        controller.handle("\x1b")  # A mode selection interrupts active movement on the robot.
        return "목표 속도 0 · 평지 정책은 실기체 FSM과 자세 전환을 지원하지 않습니다."
    if key in SPEED_LIMITS:
        return "Run 속도 상한은 실기체 기능입니다."
    if key == "f":
        return "Unitree RL Gym 평지 보행 · " + controller.speed_summary()
    was_moving = controller.moving_key is not None
    message = controller.handle("\x1b" if key == "?" else key, received_at=received_at)
    if key == "?":
        return HELP + "\n" + controller.speed_summary()
    if key in VELOCITY and message and controller.moving_key == key:
        return "모의 목표 vx={:.3f} vy={:.3f} m/s yaw={:.3f} rad/s".format(*controller.client.velocity)
    if key in ("k", "K", " ") or (was_moving and controller.moving_key is None and key not in VELOCITY):
        return "모의 목표 속도 0"
    return message


class G1Walk:
    """Same policy inputs, gains, action conversion and timing as upstream g1.yaml."""

    def __init__(self, unitree_root, configure_scene=None):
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
        if configure_scene is None:
            self.model = mujoco.MjModel.from_xml_path(asset("xml_path"))
        else:
            spec = mujoco.MjSpec.from_file(asset("xml_path"))
            configure_scene(spec)
            self.model = spec.compile()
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


def smoke(walk, recorder, controller):
    """Drive exactly the interactive key mapper with a deterministic simulation clock."""
    phase_dx = {}
    min_z = float("inf")
    # Include a full second without repeats after the reverse command.
    for phase, seconds, key in (("settle", 2, None), ("forward", 4, "i"), ("stop", 2, "k"),
                                ("backward", 4, ","), ("timeout", 2, None)):
        x0 = float(walk.data.qpos[0])
        for index in range(round(seconds / walk.model.opt.timestep)):
            if key and index % walk.config["control_decimation"] == 0:
                handle_key(controller, key)
            controller.tick()
            walk.step(controller.client.velocity)
            recorder.sample(walk.data)
            min_z = min(min_z, float(walk.data.qpos[2]))
        phase_dx[phase] = round(float(walk.data.qpos[0]) - x0, 4)
    result = {
        "base_dx_m": phase_dx,
        "min_base_z_m": round(min_z, 4),
        "simulated_seconds": round(float(walk.data.time), 3),
        "final_target_velocity": controller.client.velocity,
    }
    # Regression criteria for this flat model and checkpoint, not G1 performance specifications.
    result["passed"] = bool(phase_dx["forward"] > 0.1 and phase_dx["backward"] < -0.1
                            and min_z > 0.45 and controller.client.velocity == (0.0, 0.0, 0.0)
                            and walk.np.isfinite(walk.data.qpos).all())
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 1


def interactive(walk, recorder, controller):
    import mujoco.viewer
    fd = sys.stdin.fileno()
    keys = TerminalKeys()

    def stop_and_exit(_signum, _frame):
        raise KeyboardInterrupt

    with mujoco.viewer.launch_passive(walk.model, walk.data) as viewer, keyboard_terminal(fd, stop_and_exit):
        with viewer.lock():
            viewer.cam.type = walk.mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = walk.model.body("pelvis").id
            viewer.cam.distance = 2.5
        print(HELP + "\n" + controller.speed_summary(), flush=True)
        try:
            while viewer.is_running():
                started = time.monotonic()
                if select.select([fd], [], [], 0)[0]:
                    received_at = time.monotonic()
                    key = keys.read_from(fd, controller.moving_key, controller.active_input_deadline)
                    if key == keys.exit_key:
                        break
                    status = handle_key(controller, key, received_at)
                    if status:
                        print(status, flush=True)
                if controller.tick():
                    print("키 입력 만료 · 목표 속도 0", flush=True)
                walk.step(controller.client.velocity)
                recorder.sample(walk.data)
                if walk.counter % walk.config["control_decimation"] == 0:
                    viewer.sync()
                time.sleep(max(0, walk.model.opt.timestep - (time.monotonic() - started)))
        except KeyboardInterrupt:
            pass
        finally:
            controller.close(force_stop=True)
            # Feed zero into the last policy observation before closing the local world.
            for _ in range(walk.config["control_decimation"]):
                walk.step(controller.client.velocity)
                recorder.sample(walk.data)
            print("목표 속도 0 · 시뮬레이션 종료", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unitree-root", type=Path, default=ROOT / "simulation/vendor/unitree_rl_gym")
    parser.add_argument("--smoke", action="store_true", help="headless forward/stop/reverse/timeout check")
    parser.add_argument("--run-dir", type=Path, help="new simulation run directory")
    parser.add_argument("--straight-speed", type=float, metavar="M/S",
                        help=f"고정 전후진 목표 속력 (0 초과~{MAX_STRAIGHT_SPEED:.2f} m/s)")
    parser.add_argument("--timed-velocity", action="store_true",
                        help="실기체 옵션과 동일하게 입력 만료까지 남은 속도 유효시간을 갱신")
    args = parser.parse_args(argv)
    if args.straight_speed is not None and not 0 < args.straight_speed <= MAX_STRAIGHT_SPEED:
        parser.error(f"--straight-speed는 0보다 크고 {MAX_STRAIGHT_SPEED:.2f} m/s 이하여야 합니다.")
    if not args.smoke and not sys.stdin.isatty():
        parser.error("키 입력에는 터미널이 필요합니다. 자동 검증은 --smoke를 사용하세요.")
    if not (args.unitree_root / "deploy/deploy_mujoco/configs/g1.yaml").is_file():
        parser.error("Unitree RL Gym 소스가 없습니다. 먼저 simulation 설정 가이드를 실행하세요.")
    from simulation.monitoring.sim_state import SimStateRecorder
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir = args.run_dir or ROOT / "simulation/runs" / f"walk-{stamp}"
    walk = G1Walk(args.unitree_root.resolve())
    clock = (lambda: float(walk.data.time)) if args.smoke else time.monotonic
    controller = Controller(PolicyVelocity(clock), clock=clock, straight_speed=args.straight_speed,
                            timed_velocity=args.timed_velocity)
    recorder = SimStateRecorder(walk.model, run_dir)
    print(f"시뮬레이션 기록 {run_dir.resolve()}", flush=True)
    try:
        return smoke(walk, recorder, controller) if args.smoke else interactive(walk, recorder, controller)
    finally:
        recorder.close()


if __name__ == "__main__":
    raise SystemExit(main())
