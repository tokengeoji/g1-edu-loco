#!/usr/bin/env python3
"""Generalized MuJoCo episode runner (reusing PPO94 ReplayTrace and rollout.py)."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import traceback
from types import SimpleNamespace

import mujoco
import numpy as np

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from simulation.policy import episode_trace, rollout
from simulation.policy.check_episode import validate

DEFAULT_XML = Path("/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml")
DEFAULT_CONFIG = Path("/workspace/simulation/vendor/hiking_stair")
SOURCE_COMMIT = "52162ec-local-eval"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ReplayTrace(episode_trace.EpisodeTrace):
    """PPO94-style trace subclass that also saves scene.mjb and accepted replay.npz states."""

    def __init__(self, args, robot, policy, names, signs, opened):
        super().__init__(args, robot, policy, names, signs, opened)
        self.meta["policy_mode"] = "frozen deterministic ONNX mean"
        self.meta["model_name"] = getattr(args, "model_name", None)
        self.meta["episode_spec"] = getattr(args, "episode_spec", None)
        self.meta["runner_sha256"] = sha256_file(Path(__file__))
        write_json(self.output / "manifest.json", self.meta)
        mujoco.mj_saveModel(robot.model, str(self.output / "scene.mjb"), None)
        self.qpos = [robot.data.qpos.copy()]
        self.times = [float(robot.data.time)]
        self.initial_body_xyz = robot.data.xpos[self.physics.bodies].copy()
        self.initial_body_quat = robot.data.xquat[self.physics.bodies].copy()
        physics_finish = self.physics.finish

        def record_state(robot, effort, applied, accepted, inference_id):
            physics_finish(robot, effort, applied, accepted, inference_id)
            if accepted:
                self.qpos.append(robot.data.qpos.copy())
                self.times.append(float(robot.data.time))

        self.physics.finish = record_state

    def finish(self, result):
        status = super().finish(result)
        assert len(self.qpos) == self.meta["accepted_steps"] + 1
        np.savez_compressed(
            self.output / "replay.npz",
            qpos=np.asarray(self.qpos),
            time=np.asarray(self.times),
            initial_body_xyz_m=self.initial_body_xyz,
            initial_body_quat_wxyz=self.initial_body_quat,
            run_id=self.run_id,
        )
        return status


def inspect_model(model_dir, config_path):
    try:
        policy = rollout.StairPolicy(model_dir, config_path=config_path, verify_public_sha256=False)
        print(json.dumps({"ok": True, "model_info": policy.model_info}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
                ensure_ascii=False,
            )
        )
        return 2


def load_episode_spec(matrix_path, episode_id):
    matrix = json.loads(Path(matrix_path).read_text(encoding="utf-8"))
    for ep in matrix["episodes"]:
        if ep["episode_id"] == episode_id:
            return ep
    raise KeyError(f"Episode ID {episode_id!r} not found in {matrix_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-model", action="store_true", help="verify ONNX SHA-256 and I/O shapes only")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="model")
    parser.add_argument("--matrix", type=Path, default=BASE / "eval_matrix.json")
    parser.add_argument("--episode-id")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    cli = parser.parse_args()

    if cli.inspect_model:
        sys.exit(inspect_model(cli.model_dir, cli.config))

    if not cli.episode_id or not cli.output:
        parser.error("--episode-id and --output are required unless --inspect-model is set")

    ep = load_episode_spec(cli.matrix, cli.episode_id)
    cli.output.mkdir(parents=True, exist_ok=False)

    # Seed RNG deterministically from the fixed matrix seed.
    random.seed(int(ep["seed"]))
    np.random.seed(int(ep["seed"]))

    args = SimpleNamespace(
        terrain=ep["terrain"],
        checkpoint=cli.model_dir,
        output=cli.output,
        xml=cli.xml,
        terrain_settings=dict(
            step_height=float(ep["step_height_m"]),
            step_depth=float(ep["step_depth_m"]),
            steps=int(ep["steps_per_flight"]),
            approach_m=float(ep["approach_m"]),
        ),
        speed=float(ep["speed_m_s"]),
        seconds=float(ep["seconds"]),
        seed=int(ep["seed"]),
        initial_y_m=float(ep["initial_y_m"]),
        initial_yaw_deg=float(ep["initial_yaw_deg"]),
        initial_knee_offset_rad=float(ep["initial_knee_offset_rad"]),
        terrain_friction=float(ep["terrain_friction"]),
        depth_delay_ticks=int(ep["depth_delay_ticks"]),
        depth_delay_exposures=int(ep["depth_delay_exposures"]),
        landing_hold_s=float(ep["landing_hold_s"]),
        viewer=False,
        show_depth=False,
        full_trace=True,
        source_commit=SOURCE_COMMIT,
        model_name=cli.model_name,
        episode_spec=ep,
    )

    try:
        policy = rollout.StairPolicy(cli.model_dir, config_path=cli.config, verify_public_sha256=False)
        episode_trace.EpisodeTrace = ReplayTrace
        with (args.output / "trajectory.csv").open("x", newline="", encoding="utf-8") as stream:
            trace = csv.writer(stream)
            trace.writerow(
                (
                    "sim_time_s",
                    "torso_x_m",
                    "torso_y_m",
                    "torso_z_m",
                    "torso_up_z",
                    "cmd_vx_m_s",
                    "depth_norm_min",
                    "depth_norm_max",
                    "left_landing_contact",
                    "right_landing_contact",
                    "depth_exposure_s",
                    "depth_age_at_inference_s",
                    "depth_valid_pixels",
                )
            )
            report = rollout.run(args, trace, policy=policy)
        report["model_name"] = cli.model_name
        report["episode_id"] = ep["episode_id"]
        report["episode_spec"] = ep
        write_json(args.output / "result.json", report)
        checks = validate(args.output)
        write_json(args.output / "checks.json", checks)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "episode_id": ep["episode_id"],
                    "outcome": report["outcome"],
                    "sim_time_s": report["sim_time_s"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    except Exception as exc:
        err_report = {
            "outcome": "runtime_error",
            "trace_status": "RUNTIME_ERROR",
            "model_name": cli.model_name,
            "episode_id": ep["episode_id"],
            "episode_spec": ep,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
            "session_opened_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json(args.output / "result.json", err_report)
        print(
            json.dumps(
                {
                    "status": "runtime_error",
                    "episode_id": ep["episode_id"],
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        sys.exit(3)


if __name__ == "__main__":
    main()
