# Author: Codex (IIC)
"""Compare authored reset, a named ascending tile, and a reset-only position-target initialization."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from simulation.policy.upstream import audit_play
from simulation.policy.upstream.fetch import FILES, sha256
from instinct_mj.envs.manager_based_rl_env import InstinctRlEnv
from instinct_mj.scripts.instinct_rl import play


TILE = "pyramid_stairs_inv"  # Center of this tile is the *lower* platform.
CHECKPOINT = "model_57000.pt"


def elevation_profile(model, origin):
    # Read-only geometry query on the compiled native heightfields. No robot state is changed.
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    fields = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_HFIELD)
    samples = []
    for dx in np.arange(0., 3.701, .05):
        point = [float(origin[0] + dx), float(origin[1]), 8.]
        hits = [mujoco.mj_rayHfield(model, data, int(i), point, [0., 0., -1.]) for i in fields]
        hits = [h for h in hits if h >= 0]
        samples.append([float(dx), 8. - min(hits) if hits else None])
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=["author", "stairs", "stairs-reset-target"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("/data"))
    parser.add_argument("--full-trace", action="store_true", help="capture camera, inference and solver signals")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model = args.data / CHECKPOINT
    # Re-read the bytes actually used for this run and enforce every released asset digest.
    assets = {}
    for name, (_, expected) in FILES.items():
        digest = sha256(args.data / name)
        if digest != expected:
            raise ValueError(f"Released file digest mismatch: {name}")
        assets[name] = digest

    full = None
    if args.full_trace:
        from simulation.policy.upstream.native_trace import NativeTrace
        full = NativeTrace(args.output)

    case = args.case
    logs = defaultdict(list)
    meta = dict(case=case, assets=assets, numpy=np.__version__, mujoco=mujoco.__version__)
    original_config = play.load_env_cfg
    original_reset = InstinctRlEnv._reset_idx
    original_loop = play._run_headless_rollout

    def config(*pargs, **kwargs):
        cfg = original_config(*pargs, **kwargs)
        if case != "author":
            cfg.seed = 42
            cfg.events["reset_base"].params["pose_range"] = {"x": (0., 0.), "y": (0., 0.), "yaw": (0., 0.)}
        return cfg

    def reset(env, env_ids):
        # The hook runs before scene.write_data_to_sim() in the author's first reset.
        if logs["candidate_start_s"]:
            raise RuntimeError("Episode ended; stop before any further reset")
        meta["reset_count"] = meta.get("reset_count", 0) + 1
        if case != "author":
            terrain = env.scene.terrain
            col = list(terrain.terrain_generator.cfg.sub_terrains).index(TILE)
            terrain.terrain_levels[env_ids] = 0
            terrain.terrain_types[env_ids] = col
            terrain.env_origins[env_ids] = terrain.terrain_origins[0, col]
        result = original_reset(env, env_ids)
        robot = env.scene["robot"]
        meta["reset_q_native_rad"] = robot.data.joint_pos[0].detach().cpu().tolist()
        meta["reset_request_before_native_rad"] = robot.data.joint_pos_target[0].detach().cpu().tolist()
        if case == "stairs-reset-target":
            # Keep lag and first action intact. Populate the reset request with the actual pose before it enters the queue.
            robot.set_joint_position_target(robot.data.joint_pos[env_ids].clone(), env_ids=env_ids)
        meta["reset_request_after_native_rad"] = robot.data.joint_pos_target[0].detach().cpu().tolist()
        meta["reset_q_after_native_rad"] = robot.data.joint_pos[0].detach().cpu().tolist()
        return result

    def capture_rollout(env, policy, num_steps):
        meta["obs_segments"] = env._vec_env.get_obs_segments()
        def capture(obs):
            if full:
                full.policy_start()
            try:
                action = policy(obs)
            finally:
                if full:
                    full.active = False
            logs["policy_time_s"].append(float(env.unwrapped.sim.wp_data.time.numpy().ravel()[0]))
            logs["policy_observation"].append(obs[0].detach().cpu().numpy().copy())
            logs["raw_action"].append(action[0].detach().cpu().numpy().copy())
            return action
        return original_loop(env, capture, num_steps=num_steps)

    class TraceAudit(audit_play.PlayAudit):
        def begin_control(self, env):
            super().begin_control(env)
            if "native_joint_names" in meta:
                return
            meta["native_joint_names"] = list(self.robot.joint_names)
            self.probe = mujoco.MjData(self.model)
            body_names = [self.model.body(i).name.rsplit("/", 1)[-1] for i in range(self.model.nbody)]
            self.links = [body_names.index(name) for name in ("torso_link", "left_ankle_roll_link", "right_ankle_roll_link")]
            meta["pose_link_names"] = [body_names[i] for i in self.links]
            term = env.command_manager.get_term("base_velocity")
            meta["first_command"] = term.command[0].detach().cpu().tolist()
            meta["target_patch_world_xyz_m"] = term.pos_command_w[0].detach().cpu().tolist()
            t = self.report["initial_terrain"]
            origin = t["origin_xyz_m"]
            profile = elevation_profile(self.model, origin)
            meta["terrain_profile_dx_z_m"] = profile
            if case != "author":
                if t["origin_tile_type"] != TILE or t["terrain_levels"] != 0:
                    raise ValueError("Named tile or level mismatch")
                z0, z1 = profile[0][1], profile[-1][1]
                if z0 is None or z1 is None or z1 <= z0 or meta["target_patch_world_xyz_m"][0] <= origin[0]:
                    raise ValueError("Could not verify frontal ascent from the compiled terrain and goal")
        def observe(self, sim, phase):
            # Transform the native integrated generalized coordinates on private MjData.
            self.probe.qpos[:] = sim.wp_data.qpos.numpy()[0]
            mujoco.mj_kinematics(self.model, self.probe)
            label = "before" if phase == "before_physics" else "after"
            logs[label + "_link_xyz_m"].append(self.probe.xpos[self.links])
            logs[label + "_link_quat_wxyz"].append(self.probe.xquat[self.links])
            if full:
                full.physics(self, sim, phase)
            if phase == "after_physics":
                d = sim.wp_data
                logs["post_time_s"].append(float(d.time.numpy().ravel()[0]))
                logs["post_q_rad"].append(self.sign * d.qpos.numpy()[0, self.qadr])
                logs["post_dq_rad_s"].append(self.sign * d.qvel.numpy()[0, self.vadr])
                logs["post_qfrc_actuator_nm"].append(self.sign * d.qfrc_actuator.numpy()[0, self.vadr])
            super().observe(sim, phase)

        def check_commands(self, sim, q, v, stamp):
            d = sim.wp_data
            if np.any(d.xfrc_applied.numpy()) or np.any(d.qfrc_applied.numpy()):
                raise RuntimeError("External forces reached native simulation; stopped before integration")
            ctrl = d.ctrl.numpy()[0]
            logs["request_rad"].append(self.sign * self.robot.data.joint_pos_target[0].detach().cpu().numpy()[self.command_cols])
            logs["delayed_rad"].append(self.sign * ctrl[self.pos_ids])
            logs["pre_q_rad"].append(q.copy())
            logs["pre_dq_rad_s"].append(v.copy())
            logs["pre_qfrc_actuator_nm"].append(self.sign * d.qfrc_actuator.numpy()[0, self.vadr])
            # A reset write supplies buffer entry -1; candidate zero is the first policy write.
            # The lag is capped by populated entries just as in native DelayBuffer.compute().
            lag = np.zeros(29, dtype=int)
            for actuator in self.robot.actuators:
                buffer = actuator._delay_buffer
                if buffer is not None:
                    valid = min(int(buffer.current_lags[0].item()), int(buffer._buffer.current_length[0].item()) - 1)
                    lag[actuator.target_ids.detach().cpu().numpy()] = max(0, valid)
            logs["delayed_source_physics_step"].append(len(logs["candidate_start_s"]) - lag[self.command_cols])
            logs["candidate_start_s"].append(stamp["time_s"])
            if full:
                full.command(self, sim, q, v)
            super().check_commands(sim, q, v, stamp)

    limits = Path(__file__).resolve().parents[3] / "docs/experiments/2026-12-07-paper-original/edu29-limits.json"
    argv = ["audit_play", "--limits", str(limits), "--report", str(args.output / "joints.json"), "--",
            "Instinct-Parkour-Target-Amp-G1-Play-v0", "--load-run", str(args.data), "--checkpoint-file",
            str(model), "--device", "cuda:0", "--num-envs", "1", "--viewer", "none", "--max-steps", "300"]
    meta["argv"] = argv
    try:
        with ExitStack() as stack:
            if full:
                full.install(stack)
            for obj, key, replacement in ((play, "load_env_cfg", config), (InstinctRlEnv, "_reset_idx", reset),
                                          (play, "_run_headless_rollout", capture_rollout),
                                          (audit_play, "PlayAudit", TraceAudit), (sys, "argv", argv)):
                stack.enter_context(patch.object(obj, key, replacement))
            return audit_play.main()
    finally:
        if full:
            full.save()
        (args.output / "diagnostic.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        np.savez_compressed(args.output / "trace.npz", episode_id=args.output.name,
                            **{k: np.asarray(v) for k, v in logs.items()})


if __name__ == "__main__":
    sys.exit(main())
