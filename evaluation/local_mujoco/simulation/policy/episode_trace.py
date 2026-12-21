# Author: Codex (IIC)
"""Write time-aligned SIM diagnostics. All arrays use policy joint order."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import sys

import mujoco
import numpy as np
import onnxruntime

from simulation.mujoco.g1_hardware import URDF_SHA256
from simulation.policy.prepare import FILES
from simulation.policy.physics_trace import PhysicsTrace


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


# Trailing dimensions allow consumers to read cancelled zero-sample episodes.
DEPTH = dict(frame_id=(), exposure_s=(), raw_axial_m=(36,64), invalid_mask=(36,64),
             processed=(18,32), origin_xyz_m=(3,), rotation_to_world=(3,3), visible_geom_id=(36,64))
POLICY = dict(inference_id=(), time_s=(), raw_body=(96,), normalized_body=(96,), body_history=(768,),
              frame_id=(8,), exposure_s=(8,), frame_age_s=(8,), encoder_input=(8,18,32), embedding=(128,),
              actor_input=(896,), action=(29,), previous_action=(29,))
COMMAND = dict(time_s=(), inference_id=(), velocity_command=(3,), raw_policy_target_rad=(29,),
               mapped_target_rad=(29,), position_clipped_rad=(29,), applied_target_rad=(29,),
               previous_target_rad=(29,), position_clip_mask=(29,), rate_clip_mask=(29,))


def columns_to_arrays(columns, shapes):
    arrays = {}
    for key, shape in shapes.items():
        if columns[key]:
            arrays[key] = np.stack(columns[key])
        else:
            dtype = bool if key.endswith("mask") else np.int64 if key.endswith("_id") else float
            arrays[key] = np.empty((0,) + shape, dtype=dtype)
    return arrays


class EpisodeTrace:
    def __init__(self, args, robot, policy, names, signs, opened):
        self.output = args.output
        self.policy_rows = defaultdict(list)
        self.command_rows = defaultdict(list)
        self.depth_rows = defaultdict(list)
        self.frames_by_time = {}
        self.physics = PhysicsTrace(robot)
        self.run_id = args.output.name
        self.arrays = dict(joint_names=np.array(names), signs=signs, q_default_policy_rad=robot.default,
                           action_scale=robot.action_scale, kp=robot.kp, kd=robot.kd,
                           lower_rad=robot.limits.lower, upper_rad=robot.limits.upper,
                           max_dq_rad_s=robot.limits.velocity, max_torque_nm=robot.limits.effort)
        model = robot.model
        source_dir = Path(__file__).resolve().parent
        files = [source_dir / name for name in ("rollout.py", "episode_trace.py", "physics_trace.py", "stair_depth.py")]
        if args.terrain in ("stairs", "stairs_down", "stairs_up_down"):
            files.append(source_dir / "descent.py")
        files.extend(source_dir.parent / "mujoco" / name for name in
                     ("g1_hardware.py", "g1_model_check.py", "depth_profile.py", "terrain_scene.py"))
        model_info = getattr(policy, "model_info", None)
        model_hashes = model_info["files_sha256"] if model_info else FILES
        self.meta = dict(schema=1, run_id=self.run_id, opened_utc=opened, status="INCOMPLETE",
                         argv=sys.argv, python=platform.python_version(), machine=platform.machine(),
                         mujoco=mujoco.__version__, onnxruntime=onnxruntime.__version__, numpy=np.__version__,
                         providers=policy.actor.get_providers(), model_sha256=model_hashes,
                         model_info=model_info, xml=str(args.xml),
                         xml_sha256=file_hash(args.xml), urdf_sha256=URDF_SHA256,
                         urdf_effort_limits_nm=robot.urdf_effort_limits.tolist(),
                         edu_effort_limits_nm=robot.limits.effort.tolist(),
                         simulation_total_mass_kg=float(model.body_mass.sum()),
                         code_sha256={f.name: file_hash(f) for f in files}, source_commit=args.source_commit,
                         seed=args.seed, initial_y_m=args.initial_y_m,
                         initial_yaw_deg=getattr(args, "initial_yaw_deg", 0.0),
                         initial_knee_offset_rad=args.initial_knee_offset_rad,
                         terrain_friction=getattr(args, "terrain_friction", 1.0),
                         initial_qpos=robot.data.qpos.tolist(), initial_qvel=robot.data.qvel.tolist(),
                         depth_delay_ticks=args.depth_delay_ticks,
                         depth_delay_exposures=getattr(args, "depth_delay_exposures", 0),
                         landing_hold_s=args.landing_hold_s,
                         duration_limit_s=args.seconds, forward_m_s=args.speed, command_start_s=1.,
                         physics_dt_s=model.opt.timestep, policy_dt_s=.02, body_scales=policy.scales,
                         gravity_m_s2=model.opt.gravity.tolist(), integrator=int(model.opt.integrator),
                         solver=int(model.opt.solver), iterations=int(model.opt.iterations),
                         camera=robot.camera.report(), outcome=None)
        write_json(self.output / "manifest.json", self.meta)
        terrain_geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] == 0]
        write_json(self.output / "terrain.json", dict(run_id=self.run_id, design=robot.truth,
                   geom_names=[model.geom(i).name for i in range(model.ngeom)],
                   world_geoms=[dict(id=i, name=model.geom(i).name, friction=model.geom_friction[i].tolist(),
                                     priority=int(model.geom_priority[i]),
                                     pos=model.geom_pos[i].tolist(), size=model.geom_size[i].tolist()) for i in terrain_geoms],
                   source="LAB MJCF / course_boxes; evaluation only", measured_material=None))

    def frame(self, camera, origin, rotation):
        idx = camera.frames_captured - 1
        self.frames_by_time[camera.sample_time_s] = idx
        raw = camera.latest_raw
        values = dict(frame_id=idx, exposure_s=camera.sample_time_s, raw_axial_m=raw,
                      invalid_mask=~np.isfinite(raw), processed=camera.latest_input, origin_xyz_m=origin,
                      rotation_to_world=rotation, visible_geom_id=np.where(np.isfinite(raw),
                      camera.geomids.reshape(raw.shape), -1))
        for k, v in values.items():
            self.depth_rows[k].append(v)

    def inference(self, values, time_s, policy):
        normalized = np.concatenate([h[-1] for h in policy.histories.values()])
        frames = policy.last_frame_times_s
        idx = len(self.policy_rows["inference_id"])
        row = dict(inference_id=idx, time_s=time_s, raw_body=np.concatenate(values), normalized_body=normalized,
                   body_history=policy.last_actor_input[0, :768], frame_id=[self.frames_by_time[t] for t in frames],
                   exposure_s=frames, frame_age_s=time_s-frames, encoder_input=policy.last_encoder_input[0],
                   embedding=policy.last_actor_input[0, 768:], actor_input=policy.last_actor_input[0],
                   action=policy.prev, previous_action=values[-1])
        for k, v in row.items():
            self.policy_rows[k].append(v)

    def command(self, raw, position, applied, previous, command, time_s, inference_id):
        row = dict(time_s=time_s, inference_id=inference_id, velocity_command=command,
                   raw_policy_target_rad=raw*self.arrays["signs"], mapped_target_rad=raw,
                   position_clipped_rad=position, applied_target_rad=applied, previous_target_rad=previous,
                   position_clip_mask=np.abs(raw-position)>1e-10, rate_clip_mask=np.abs(position-applied)>1e-10)
        for k, v in row.items():
            self.command_rows[k].append(v)

    def finish(self, result):
        self.physics.write(self.output)
        n = len(self.policy_rows["inference_id"])
        pairs = (("depth_frames", self.depth_rows, DEPTH), ("policy_steps", self.policy_rows, POLICY),
                 ("commands", self.command_rows, COMMAND))
        for name, columns, shapes in pairs:
            static = self.arrays if name == "commands" else {}
            np.savez_compressed(self.output / (name+".npz"), run_id=self.run_id, **static, **columns_to_arrays(columns, shapes))
        checks = [len(self.frames_by_time) == result["policy_depth_sensor"]["frames_captured"],
                  len(self.command_rows["inference_id"]) == n]
        with np.load(self.output / "physics_steps.npz") as p:
            times, ok = p["time_post_s"], p["accepted"]
            checks.extend([len(ok) == round(result["sim_time_s"] / self.meta["physics_dt_s"]) + int((~ok).sum()),
                           (~ok).sum() == int(result["outcome"] == "hardware_limit_exceeded"),
                           not np.any(~ok[:-1]), n == len(np.unique(p["inference_id"]))])
            if len(times):
                checks.append(np.all(np.diff(times) > 0))
        self.meta.update(status="COMPLETE" if all(checks) else "INVALID", outcome=result["outcome"],
                         camera=result["policy_depth_sensor"],
                         inferences=n, frames=len(self.frames_by_time), candidate_steps=len(ok),
                         accepted_steps=int(ok.sum()), result_sim_time_s=result["sim_time_s"])
        write_json(self.output / "manifest.json", self.meta)
        return self.meta["status"]
