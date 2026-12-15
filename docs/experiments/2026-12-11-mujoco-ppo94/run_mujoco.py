# Author: Codex (IIC)
"""Run one frozen-checkpoint MuJoCo episode and retain accepted states for video."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import onnxruntime as ort

from simulation.policy import episode_trace, rollout
from simulation.policy.check_episode import validate

BASE = Path(__file__).resolve().parent
SOURCE = "f09325f574ebb6fc02f27a256b0df30e610c526d"
COURSES = {"up": "stairs", "down": "stairs_down", "continuous": "stairs_up_down"}

def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class ReplayTrace(episode_trace.EpisodeTrace):
    def __init__(self, args, robot, policy, names, signs, opened):
        super().__init__(args, robot, policy, names, signs, opened)
        self.meta["public_configuration_bundle_hashes"] = self.meta.pop("model_sha256")
        self.meta["model_sha256"] = {**policy.export["files"], policy.export["checkpoint"]: policy.export["sha256"]}
        self.meta["policy_mode"] = "frozen deterministic PPO mean"
        self.meta["runner_sha256"] = sha(Path(__file__))
        self.meta["simulation_total_mass_kg"] = float(robot.model.body_mass.sum())
        write(self.output / "manifest.json", self.meta)
        mujoco.mj_saveModel(robot.model, str(self.output / "scene.mjb"), None)
        self.qpos = [robot.data.qpos.copy()]
        self.times = [float(robot.data.time)]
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
        np.savez_compressed(self.output / "replay.npz", qpos=np.asarray(self.qpos),
                            time=np.asarray(self.times), run_id=self.run_id)
        return status

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("course", choices=COURSES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--xml", type=Path, default=Path("/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml"))
    parser.add_argument("--config", type=Path, default=Path("/workspace/simulation/vendor/hiking_stair"))
    cli = parser.parse_args()
    args = SimpleNamespace(terrain=COURSES[cli.course],checkpoint=cli.config,output=cli.output,xml=cli.xml,
                           terrain_settings=dict(step_height=.065, step_depth=.35, steps=4, approach_m=.85),
                           speed=.5,seconds=24. if cli.course=="continuous" else 12.,seed=None,
                           initial_y_m=0.,initial_knee_offset_rad=0.,depth_delay_ticks=0,landing_hold_s=1.,
                           viewer=False,show_depth=False,full_trace=True,source_commit=SOURCE)
    policy = rollout.StairPolicy(args.checkpoint)
    policy.export = json.loads((BASE / "model/export.json").read_text())
    assert policy.export["sha256"] == "d3ff2485a6536d42f3f699e02b16f4abbe5d37eb8231e5ac0fed4e6655637633"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    for label in ("encoder", "actor"):
        path = BASE / "model" / (label + ".onnx")
        assert sha(path) == policy.export["files"][path.name]
        setattr(policy, label, ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]))
    episode_trace.EpisodeTrace = ReplayTrace
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "trajectory.csv").open("x", newline="") as stream:
        trace = csv.writer(stream)
        trace.writerow(("sim_time_s","torso_x_m","torso_y_m","torso_z_m","torso_up_z","cmd_vx_m_s",
                        "depth_norm_min","depth_norm_max","left_landing_contact","right_landing_contact",
                        "depth_exposure_s","depth_age_at_inference_s","depth_valid_pixels"))
        report = rollout.run(args, trace, policy=policy)
    report["checkpoint_sha256"] = policy.export["sha256"]
    report["ppo_update"] = 94
    write(args.output / "result.json", report)
    write(args.output / "checks.json", validate(args.output))
    print(cli.course, report["outcome"], report["sim_time_s"], flush=True)

if __name__ == "__main__":
    main()
