# Author: Codex (IIC)
"""Read-only taps on the released InstinctMJ camera, inference and guarded physics path."""
from collections import defaultdict
from contextlib import ExitStack
import json
from unittest.mock import patch

import mujoco
import mujoco_warp
import numpy as np
from instinct_mj.sensors.noisy_camera.noisy_camera import NoisyCameraMixin
from instinct_rl.runners import OnPolicyRunner
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.managers.observation_manager import ObservationManager


def host(value):
    return value.detach().cpu().numpy().copy()


class NativeTrace:
    def __init__(self, directory):
        self.directory = directory
        self.rows = defaultdict(list)
        self.meta = {"schema": 1, "episode_id": directory.name}
        self.active = False
        self.camera_ids = None
        self.latest_terms = None
        self.contact_data = None

    def install(self, stack):
        camera_update = NoisyCameraMixin.update_history_buffers
        group_compute = ObservationManager.compute_group
        get_policy = OnPolicyRunner.get_inference_policy

        def camera(sensor, env_ids):
            result = camera_update(sensor, env_ids)
            self.capture_image(sensor)
            return result

        def group(manager, group_name, *args, **kwargs):
            if group_name != "policy":
                return group_compute(manager, group_name, *args, **kwargs)
            # Wrap the actual single term evaluations. Re-evaluating noisy observations would alter RNG.
            raw = {}
            with ExitStack() as terms:
                for name, cfg in zip(manager._group_obs_term_names[group_name],
                                     manager._group_obs_term_cfgs[group_name], strict=True):
                    func = cfg.func

                    def record(*a, _name=name, _func=func, **kw):
                        value = _func(*a, **kw)
                        raw[_name] = host(value[0])
                        if _name == "depth_image" and self.camera_ids is not None:
                            slots = (_func.sensor_history_length - _func.frame_offset
                                     - _func._num_delayed_frames[0] - 1).long()
                            raw["selected_slots"] = host(slots)
                            raw["capture_ids"] = self.camera_ids[raw["selected_slots"]].copy()
                            raw["delay_frames"] = float(_func._num_delayed_frames[0].item())
                        return value

                    terms.enter_context(patch.object(cfg, "func", record))
                result = group_compute(manager, group_name, *args, **kwargs)
            raw["time_s"] = float(manager._env.sim.wp_data.time.numpy()[0])
            self.latest_terms = raw
            return result

        process_action = JointPositionAction.process_actions

        def action(term, values):
            result = process_action(term, values)
            self.meta["action_target_names"] = list(term.target_names)
            self.meta["action_clip"] = term.cfg.clip
            self.rows["scaled_target_before_clip_rad"].append(host((term._raw_actions * term._scale + term._offset)[0]))
            self.rows["scaled_target_after_clip_rad"].append(host(term._processed_actions[0]))
            self.rows["encoder_bias_rad"].append(host(term._entity.data.encoder_bias[0, term._target_ids]))
            return result

        def inference(runner, *args, **kwargs):
            policy = get_policy(runner, *args, **kwargs)
            ac = runner.alg.actor_critic
            modules = dict(ac.named_modules())
            depth_name, = [n for n in modules if n.startswith("encoders.") and n.endswith(".depth_encoder")]
            self.meta["hook_modules"] = [depth_name, "actor"]
            for module, in_name, out_name in ((modules[depth_name], "encoder_input", "depth_embedding"),
                                              (ac.actor, "actor_input", "actor_output")):
                def snapshot(_, args, output, i=in_name, o=out_name):
                    if self.active:
                        self.rows[i].append(host(args[0][0]))
                        self.rows[o].append(host(output[0]))
                stack.callback(module.register_forward_hook(snapshot).remove)
            return policy

        for obj, name, new in ((NoisyCameraMixin, "update_history_buffers", camera),
                               (ObservationManager, "compute_group", group),
                               (OnPolicyRunner, "get_inference_policy", inference),
                               (JointPositionAction, "process_actions", action)):
            stack.enter_context(patch.object(obj, name, new))

    def capture_image(self, sensor):
        key = "distance_to_image_plane"
        processed = key + "_noised"
        data = sensor._camera_data
        output = data.output
        history = host(output[processed + "_history"][0, ..., 0])
        capture_id = len(self.rows["capture_time_s"])
        first = int(sensor.output_history_buffers[processed].current_length[0].item()) == 1
        if first:
            self.camera_ids = np.full(len(history), capture_id, dtype=np.int64)
        else:
            self.camera_ids = np.r_[self.camera_ids[1:], capture_id]
        distance = host(sensor.raycast_data.distances[0]).reshape(sensor.image_shape)
        for name, value in (
            ("capture_time_s", float(sensor._runtime_data.time[0].item())),
            ("camera_frame", int(sensor._frame[0].item())), ("camera_world_xyz_m", host(data.pos_w[0])),
            ("camera_world_quat_wxyz", host(data.quat_w_world[0])), ("camera_K", host(data.intrinsic_matrices[0])),
            ("ray_distance_m", distance), ("invalid_rays", distance < 0),
            ("raw_depth_m", host(output[key][0, ..., 0])), ("processed_depth", host(output[processed][0, ..., 0])),
            ("sensor_history", history), ("sensor_history_capture_ids", self.camera_ids.copy()),
        ):
            self.rows[name].append(value)

    def policy_start(self):
        self.active = True
        raw = self.latest_terms
        if raw is None or "capture_ids" not in raw:
            raise RuntimeError("Native policy camera history has no observed capture provenance")
        for name, value in raw.items():
            self.rows["policy_term_" + name].append(value)

    def physics(self, audit, sim, phase):
        model, native = audit.model, sim.wp_data
        if self.contact_data is None:
            self.contact_data = mujoco.MjData(model)
            self.meta["joint_names"] = list(audit.names)
            self.meta["geom_names"] = [model.geom(i).name for i in range(model.ngeom)]
            self.meta["foot_body_ids"] = [int(i) for i in audit.links[1:]]
        # Import solver contacts, including the GPU solver's constraint-force ordering.
        data = self.contact_data
        mujoco_warp.get_data_into(data, model, native)
        label = "before" if phase == "before_physics" else "after"
        index = len(self.rows[label + "_time_s"])
        self.rows[label + "_time_s"].append(data.time)
        self.rows[label + "_qpos"].append(data.qpos.copy())
        self.rows[label + "_qvel"].append(data.qvel.copy())
        self.rows[label + "_actuator_force_nm"].append(audit.sign * data.qfrc_actuator[audit.vadr])
        foot_touch = np.zeros(2, dtype=bool)
        for c in range(data.ncon):
            contact = data.contact[c]
            wrench = np.zeros(6)
            mujoco.mj_contactForce(model, data, c, wrench)
            geom = np.asarray(contact.geom).copy()
            bodies = model.geom_bodyid[geom]
            foot_touch |= [link in bodies for link in audit.links[1:]]
            for name, value in (("sample", index), ("geom_ids", geom), ("gap_m", contact.dist),
                                ("position_m", contact.pos.copy()), ("frame", contact.frame.copy()),
                                ("wrench_contact_frame", wrench)):
                self.rows[label + "_contact_" + name].append(value)
        self.rows[label + "_foot_contact"].append(foot_touch)
        # Kinematics at integrated q (GPU solver contacts above refer to its last collision evaluation).
        probe = audit.probe
        probe.qvel[:] = data.qvel
        mujoco.mj_comPos(model, probe)
        mujoco.mj_comVel(model, probe)
        velocities = np.zeros((len(audit.links), 6))
        for i, link in enumerate(audit.links):
            mujoco.mj_objectVelocity(model, probe, mujoco.mjtObj.mjOBJ_BODY, link, velocities[i], 0)
        self.rows[label + "_world_angular_linear_velocity"].append(velocities)

    def command(self, audit, sim, q, v):
        model = sim.wp_model
        ctrl = sim.wp_data.ctrl.numpy()[0]
        gain = model.actuator_gainprm.numpy().reshape(-1, audit.model.nu, 10)[0]
        bias = model.actuator_biasprm.numpy().reshape(-1, audit.model.nu, 10)[0]
        native_q, native_v = audit.sign * q, audit.sign * v
        raw = np.zeros(len(q))
        for ids in (audit.pos_ids, audit.vel_ids):
            raw += gain[ids, 0] * ctrl[ids] + bias[ids, 0] + bias[ids, 1] * native_q + bias[ids, 2] * native_v
        caps = model.jnt_actfrcrange.numpy().reshape(-1, audit.model.njnt, 2)[0, audit.jids]
        capped = np.where(audit.model.jnt_actfrclimited[audit.jids], np.clip(raw, caps[:, 0], caps[:, 1]), raw)
        self.rows["requested_pd_torque_nm"].append(audit.sign * raw)
        self.rows["native_capped_pd_torque_nm"].append(audit.sign * capped)
        self.rows["delayed_velocity_rad_s"].append(audit.sign * ctrl[audit.vel_ids])
        self.rows["target_feedforward_nm"].append(
            audit.sign * host(audit.robot.data.joint_effort_target[0])[audit.command_cols])
        self.rows["target_velocity_rad_s"].append(
            audit.sign * host(audit.robot.data.joint_vel_target[0])[audit.command_cols])

    def save(self):
        values = {key: np.asarray(val) for key, val in self.rows.items()}
        # Zero-step rejections have no integrated samples or post-step contacts.
        for label in ("before", "after"):
            for key, shape, dtype in (
                    ("time_s", (), float), ("qpos", (36,), float), ("qvel", (35,), float),
                    ("actuator_force_nm", (29,), float), ("foot_contact", (2,), bool),
                    ("world_angular_linear_velocity", (3, 6), float),
                    ("contact_sample", (), int), ("contact_geom_ids", (2,), int), ("contact_gap_m", (), float),
                    ("contact_position_m", (3,), float), ("contact_frame", (9,), float),
                    ("contact_wrench_contact_frame", (6,), float)):
                values.setdefault(label + "_" + key, np.empty((0, *shape), dtype=dtype))
        np.savez_compressed(self.directory / "native-signals.npz", episode_id=self.directory.name, **values)
        (self.directory / "native-signals.json").write_text(json.dumps(self.meta, indent=2, allow_nan=False) + "\n")
