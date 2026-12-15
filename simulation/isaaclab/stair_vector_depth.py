# Author: Codex (IIC)
"""Parallel RTX stereo depth and released Stair observation history."""
from collections import deque
import math

import numpy as np
import torch
from torch.nn import functional as F

from simulation.isaaclab.stair_sensor_trial import ActorSensorTrial, masked_blur, matching_right_depth, stereo_profile
from simulation.isaaclab.stair_policy import (
    DEPTH_HIST_SLOTS, DEPTH_HZ, OBS_TERMS, OBS_WIDTHS, PHYSICS_HZ, POLICY_TICKS, load_config,
)
from simulation.mujoco.depth_profile import (
    CAMERA_RANGE_M, DEPTH_UNIT_M, DEPTH_VGA_HFOV_DEG, DEPTH_VGA_VFOV_DEG, STEREO_BASELINE_M,
)


class VectorStairDepth:
    """Stack two tiled eye renders in fixed course-slot order."""

    def __init__(self, num_envs, camera_cfg, device):
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import TiledCamera, TiledCameraCfg
        from isaaclab.utils.math import quat_apply
        from isaacsim.core.utils.prims import define_prim

        self.num_envs = num_envs
        self.stereo_filter = stereo_profile()
        self.device = torch.device(device)
        pattern = camera_cfg["pattern_cfg"]
        self.h, self.w = pattern["height"], pattern["width"]
        if (self.h, self.w) != (36, 64):
            raise ValueError("Expected the release 64×36 policy grid")
        mount = torch.tensor(camera_cfg["offset"]["pos"], device=self.device)
        self.rotation = torch.tensor(camera_cfg["offset"]["rot"], device=self.device)
        self.rotation /= self.rotation.norm()
        baseline = self.rotation.new_tensor((0., -STEREO_BASELINE_M, 0.))
        self.offsets = (mount, mount + quat_apply(self.rotation, baseline))

        # Spawn under neutral Xforms. The USD XForm view of a camera parented
        # under an articulation can be stale with Fabric active.
        self.lane_z = None
        self.parents = [f"/World/StairBatchCameras/Slot_{i:04d}" for i in range(num_envs)]
        for parent in self.parents:
            define_prim(parent, "Xform")
        self.cameras = [
            TiledCamera(TiledCameraCfg(
                prim_path=f"/World/StairBatchCameras/Slot_.*/{side}",
                width=3 * self.w, height=3 * self.h,
                update_period=0., update_latest_camera_pose=True,
                data_types=["distance_to_image_plane"], depth_clipping_behavior="none",
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=pattern["focal_length"],
                    horizontal_aperture=pattern["horizontal_aperture"],
                    vertical_aperture=pattern["vertical_aperture"],
                    clipping_range=(camera_cfg["min_distance"], CAMERA_RANGE_M[1] + .1),
                ),
            ))
            for side in ("Left", "Right")
        ]
        rows = 3 * torch.arange(self.h, device=self.device) + 1
        cols = 3 * torch.arange(self.w, device=self.device) + 1
        self.row_index = rows
        self.row, self.col = torch.meshgrid(rows, cols, indexing="ij")
        self.eye_tan_x = math.tan(math.radians(DEPTH_VGA_HFOV_DEG / 2))
        self.eye_tan_y = math.tan(math.radians(DEPTH_VGA_VFOV_DEG / 2))
        self.view_indices = None

    def reset(self):
        for camera in self.cameras:
            camera.reset()
        if self.view_indices is None:
            # Tiled output follows the camera view prim order.
            # Resolve slots by USD path, independent of the view's sort order.
            indices = []
            for side, camera in zip(("Left", "Right"), self.cameras):
                view_paths = camera._view.prim_paths
                if len(view_paths) != self.num_envs:
                    raise ValueError(f"Unexpected {side} rendered tile count: {len(view_paths)}")
                by_path = {path: i for i, path in enumerate(view_paths)}
                indices.append(torch.tensor([by_path[f"{parent}/{side}"] for parent in self.parents],
                                            device=self.device, dtype=torch.long))
            self.view_indices = tuple(indices)

    def read(self, sim, torso_pose, ids=None):
        from isaaclab.utils.math import quat_apply, quat_mul

        if torso_pose.shape != (self.num_envs, 7):
            raise ValueError("Tiled stereo needs one accepted torso pose per slot")
        views = self.view_indices
        if ids is not None:
            torso_pose = torso_pose[ids]
            views = tuple(view[ids] for view in views)
        if self.lane_z is not None:
            torso_pose = torso_pose.clone()
            torso_pose[:, 2] += self.lane_z if ids is None else self.lane_z[ids]
        torso_q = torso_pose[:, 3:]
        orientation = quat_mul(torso_q, self.rotation.expand_as(torso_q))
        positions = [torso_pose[:, :3] + quat_apply(torso_q, offset.expand_as(torso_pose[:, :3]))
                     for offset in self.offsets]
        for camera, xyz, indices in zip(self.cameras, positions, views):
            camera.set_world_poses(xyz, orientation, env_ids=indices, convention="world")
        sim.render()

        images, readback, frame_ids = [], [], []
        for camera, xyz, indices in zip(self.cameras, positions, views):
            camera.update(0., force_recompute=True)
            data = camera.data
            read_positions, read_quats = data.pos_w[indices], data.quat_w_world[indices]
            pos_error = (read_positions - xyz).abs().amax()
            quat_error = torch.minimum((read_quats - orientation).abs().amax(dim=1),
                                       (read_quats + orientation).abs().amax(dim=1)).amax()
            if not ((pos_error <= 1e-4) & (quat_error <= 1e-4)):
                raise RuntimeError(f"Tiled camera scene transform disagrees with its accepted torso: "
                                   f"{float(pos_error):.3g} m, quaternion {float(quat_error):.3g}")
            images.append(data.output["distance_to_image_plane"][indices, ..., 0])
            readback.append(torch.cat((read_positions, read_quats), dim=1))
            frame_ids.append(camera.frame[indices])

        left, right = images
        k = self.cameras[0].data.intrinsic_matrices[views[0]]
        fx, fy, cx, cy = [value[:, None, None] for value in (k[:, 0, 0], k[:, 1, 1], k[:, 0, 2], k[:, 1, 2])]
        z = left[:, self.row, self.col]
        u = (self.col + .5 - cx) / fx
        v = (self.row + .5 - cy) / fy
        right_u = u - STEREO_BASELINE_M / z
        right_col = torch.nan_to_num(right_u * fx + cx, nan=-1., posinf=-1., neginf=-1.).floor().long()
        right_z = right[:, self.row_index, :].gather(2, right_col.clamp(0, right.shape[2] - 1))
        if self.stereo_filter == "subpixel-v1":
            right_z = matching_right_depth(right[:, self.row_index, :], right_u * fx + cx)
        valid = (torch.isfinite(z) & (z >= CAMERA_RANGE_M[0]) & (z <= CAMERA_RANGE_M[1])
                 & (u.abs() <= self.eye_tan_x) & (v.abs() <= self.eye_tan_y)
                 & (right_u.abs() <= self.eye_tan_x) & (right_col >= 0) & (right_col < right.shape[2])
                 & ((right_z - z).abs() <= .006))
        return z.masked_fill(~valid, torch.nan), dict(
            left_axial_m=z, right_axial_m=right_z, dense_intrinsics=k,
            scene_pose_readback_w=torch.stack(readback, dim=1),
            render_frame_ids=torch.stack(frame_ids, dim=1),
            valid_pixels=valid.sum(dim=(1, 2)),
        )


class VectorStairInputs:
    """Build synchronized observations for independent courses without terrain truth."""

    def __init__(self, model_dir, num_envs, device):
        self.cfg = load_config(model_dir)
        self.num_envs = num_envs
        self.stereo_filter = stereo_profile()
        self.device = torch.device(device)
        self.scales = tuple(self.cfg["observations"]["policy"][key]["scale"] or 1. for key in OBS_TERMS)
        pipeline = self.cfg["scene"]["camera"]["noise_pipeline"]
        self.far = pipeline["depth_normalization"]["depth_range"][1]
        kernel = torch.exp(-.5 * torch.arange(-1, 2, device=device, dtype=torch.float64).square())
        self.kernel = kernel / kernel.sum()
        self.configure_trial("eval", 0, 0)
        self.reset()

    def configure_trial(self, stage, seed, rollout):
        self.sensor_trial = ActorSensorTrial(self.device, stage, seed, rollout)

    def reset(self):
        self.previous_exposure = None
        self.delivered = None
        self.histories = [deque(maxlen=8) for _ in OBS_TERMS]
        self.depth_history = deque(maxlen=37)
        self.previous = torch.zeros(self.num_envs, 29, device=self.device)
        self.latest = None
        self.frame_id = -1
        self.last_inference_tick = None
        self.depth_frame_ids = None
        self.depth_frame_ticks = None
        self.lane_clock = False
        self.lane_origin = np.zeros(self.num_envs, dtype=np.int64)
        self.next_exposure = self.lane_origin.copy()
        self.reset_ids = None
        self.rtx_reads = self.lane_exposure_count = 0

    def exposure_due(self, tick):
        return tick * DEPTH_HZ >= (self.frame_id + 1) * PHYSICS_HZ

    def suspend_lanes(self, ids):
        self.next_exposure[ids.cpu().numpy()] = -1

    def reset_lanes(self, ids, tick):
        slots = ids.cpu().numpy()
        self.lane_origin[slots] = tick
        self.next_exposure[slots] = tick
        self.previous[ids] = 0.
        self.reset_ids = ids

    @torch.no_grad()
    def capture_lanes(self, env, tick):
        """Sample each real stereo pair at local ticks ceil(k * 500/30); hold between samples."""
        self.lane_clock = True
        slots = np.flatnonzero(self.next_exposure == tick)
        if not len(slots):
            return
        ids = torch.as_tensor(slots, device=self.device)
        axial, _ = env.camera.read(env.sim, env.state["torso_pose"], ids)
        _, image = self._process_depth(axial)
        frame = (tick - self.lane_origin[slots]) * DEPTH_HZ // PHYSICS_HZ
        self.next_exposure[slots] = self.lane_origin[slots] + ((frame + 1) * PHYSICS_HZ + DEPTH_HZ - 1) // DEPTH_HZ
        if self.delivered is None:
            frame_ids = self.lane_origin.copy()
            frame_ticks = self.lane_origin.copy()
            images = image.new_empty(self.num_envs, *image.shape[1:])
        else:
            last_ids, last_ticks, last_images = self.delivered
            frame_ids, frame_ticks, images = last_ids.copy(), last_ticks.copy(), last_images.clone()
        frame_ids[slots], frame_ticks[slots], images[ids] = frame, tick, image
        self.delivered = self.latest = (frame_ids, frame_ticks, images)
        self.rtx_reads += 1
        self.lane_exposure_count += len(slots)

    def _process_depth(self, axial):
        axial = self.sensor_trial.depth(axial)
        valid = torch.isfinite(axial) & (axial >= CAMERA_RANGE_M[0]) & (axial <= CAMERA_RANGE_M[1])
        raw = ((axial.double() / DEPTH_UNIT_M).round() * DEPTH_UNIT_M).float()
        raw.masked_fill_(~valid, torch.nan)
        crop = raw[:, 18:, 16:48]
        if self.stereo_filter == "masked-blur-v1":
            image = masked_blur(crop, self.far, self.kernel)
        else:
            image = crop.nan_to_num(nan=self.far).clamp_max(self.far).double()
            image = F.pad(image, (0, 0, 1, 1), mode="reflect").unfold(1, 3, 1) @ self.kernel
            image = F.pad(image, (1, 1, 0, 0), mode="reflect").unfold(2, 3, 1) @ self.kernel
        normalized = (image / self.far).clamp(0., 1.).float()
        return raw, normalized

    @torch.no_grad()
    def capture(self, axial, tick):
        exactly_due = ((self.frame_id + 1) * PHYSICS_HZ + DEPTH_HZ - 1) // DEPTH_HZ
        if tick != exactly_due or axial.shape != (self.num_envs, 36, 64):
            raise ValueError(f"Wrong tiled depth shape or scheduled exposure tick {tick}; expected {exactly_due}")
        raw, normalized = self._process_depth(axial)
        self.frame_id += 1
        self.previous_exposure = self.latest
        self.latest = (self.frame_id, tick, normalized)
        self.delivered = self.latest
        if self.sensor_trial.enabled:
            previous = self.previous_exposure or self.latest
            delayed = self.sensor_trial.uniform(normalized[:,0,0]) < .5
            image = torch.where(delayed[:,None,None], previous[2], normalized)
            mask = delayed.cpu().numpy()
            self.delivered = (np.where(mask, previous[0], self.frame_id), np.where(mask, previous[1], tick), image)
        return raw, normalized

    @torch.no_grad()
    def observe(self, tick, angular, gravity, command, q_rel, dq):
        expected = 0 if self.last_inference_tick is None else self.last_inference_tick + POLICY_TICKS
        if expected != tick or self.latest is None or (not self.lane_clock and self.exposure_due(tick)):
            raise ValueError(f"Observation at {tick} requires current depth and policy tick {expected}")
        if self.reset_ids is not None:
            ids = self.reset_ids
            slots = ids.cpu().numpy()
            # The release policy bootstraps every history slot with its first observation.
            for frame_ids, frame_ticks, images in self.depth_history:
                frame_ids[slots] = self.delivered[0][slots]
                frame_ticks[slots] = self.delivered[1][slots]
                images[ids] = self.delivered[2][ids]
        if not self.depth_history:
            self.depth_history.extend([self.delivered] * self.depth_history.maxlen)
        else:
            self.depth_history.append(self.delivered)
        selected = [self.depth_history[i] for i in DEPTH_HIST_SLOTS]
        depth_history = torch.stack([image for _, _, image in selected], dim=1)
        self.depth_frame_ids = tuple(frame_id for frame_id, _, _ in selected)
        self.depth_frame_ticks = tuple(frame_tick for _, frame_tick, _ in selected)
        angular, gravity, q_rel, dq = self.sensor_trial.body(angular, gravity, q_rel, dq)
        terms = (angular, gravity, command, q_rel, dq, self.previous)
        for term, width, scale, history in zip(terms, OBS_WIDTHS, self.scales, self.histories):
            if term.shape != (self.num_envs, width):
                raise ValueError(f"Expected batched body term of shape {(self.num_envs, width)}")
            scaled = term * scale
            if self.reset_ids is not None:
                for old in history:
                    old[self.reset_ids] = scaled[self.reset_ids]
            if not history:
                history.extend([scaled] * history.maxlen)
            else:
                history.append(scaled)
        body_history = torch.cat([torch.stack(tuple(history), dim=1).flatten(1) for history in self.histories],
                                 dim=1)
        if not torch.isfinite(body_history).all():
            raise ValueError("Nonfinite batched body observations")
        self.reset_ids = None
        self.last_inference_tick = tick
        return body_history, depth_history

    def record_actions(self, raw):
        if raw.shape != (self.num_envs, 29) or not torch.isfinite(raw).all():
            raise ValueError("Expected 29 finite raw actions per course slot")
        self.previous = raw.detach().clone()
