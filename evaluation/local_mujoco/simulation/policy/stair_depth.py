# Author: Codex (IIC)
"""Sample geometric stereo depth on the angular grid of the released stair policy."""
from collections import deque
import mujoco
import numpy as np

from simulation.mujoco.depth_profile import (
    CAMERA_RANGE_M, DEPTH_UNIT_M, DEPTH_VGA_HFOV_DEG, DEPTH_VGA_VFOV_DEG,
    STEREO_BASELINE_M, quantize_depth_m,
)

CAPTURE_HZ = 30  # Default PC2 USB publisher, depth 640x480 in src/g1_camera.


class HeadDepth:
    def __init__(self, cfg, delay_exposures=0):
        if not isinstance(delay_exposures, (int, np.integer)) or isinstance(delay_exposures, bool) or int(delay_exposures) < 0:
            raise ValueError(f"delay_exposures must be a non-negative integer, got {delay_exposures!r}")
        self.delay_exposures = int(delay_exposures)
        self.exposure_buffer = deque(maxlen=self.delay_exposures + 1)
        p = cfg["pattern_cfg"]
        w, h = p["width"], p["height"]
        # Isaac camera axes: X forward, Y left, Z up.
        row, col = np.mgrid[:h, :w]
        tan_h = 0.5 * p["horizontal_aperture"] / p["focal_length"]
        tan_v = 0.5 * p["vertical_aperture"] / p["focal_length"]
        ry = (1 - 2 * (col + 0.5) / w) * tan_h
        rz = (1 - 2 * (row + 0.5) / h) * tan_v
        vec = np.stack([np.ones_like(ry), ry, rz], axis=-1).reshape(-1, 3)
        self.shape = h, w
        self.directions = vec / np.linalg.norm(vec, axis=1, keepdims=True)
        self.fov_deg = np.degrees(2 * np.arctan([tan_h, tan_v]))
        self.eye_tangents = np.tan(np.radians([DEPTH_VGA_HFOV_DEG, DEPTH_VGA_VFOV_DEG]) / 2)
        self.left_visible = np.all(np.abs(vec[:, 1:]) <= self.eye_tangents, axis=1)
        self.geomids = np.full(w * h, -1, np.int32)
        self.dist = np.full(w * h, -1.)
        self.offset = np.array(cfg["offset"]["pos"])
        self.quat = np.array(cfg["offset"]["rot"])
        self.rotation = np.zeros(9)
        mujoco.mju_quat2Mat(self.rotation, self.quat / np.linalg.norm(self.quat))
        self.rotation = self.rotation.reshape(3, 3)
        self.min_ray_distance = cfg["min_distance"]
        self.policy_period = cfg["update_period"]
        self.depth_range = cfg["noise_pipeline"]["depth_normalization"]["depth_range"]
        gaussian = np.exp(-0.5 * np.arange(-1, 2, dtype=float)**2)
        self.kernel = gaussian / gaussian.sum()
        self.frames_captured = 0
        self.sample_time_s = None
        self.latest_raw = None
        self.latest_input = None
        self.delivered_time_s = None
        self.delivered_raw = None
        self.delivered_input = None
        self.last_axial_m = None
        self.last_inference_time_s = None
        self.held_inferences = 0
        self.on_frame = None

    def exposure_due(self, time_s):
        # At 2 ms integration, nominal t=1/30 s is first available at t=.034.
        return time_s + 1e-10 >= self.frames_captured / CAPTURE_HZ

    @staticmethod
    def _ray_hits(model, data, origin, directions, torso):
        # The batched broad phase in MuJoCo 3.2.3 can skip a nearer occluding geom.
        ids = np.empty(len(directions), np.int32)
        distances = np.empty(len(directions))
        for i, direction in enumerate(directions):
            distances[i] = mujoco.mj_ray(model, data, origin, direction, None, True, torso, ids[i:i+1])
        return ids, distances

    def update(self, model, data, torso):
        """Capture only from an accepted physics pose at an exposure boundary."""
        if not self.exposure_due(float(data.time)):
            return
        torso_rotation = data.xmat[torso].reshape(3, 3)
        camera_rotation = torso_rotation @ self.rotation
        origin = data.xpos[torso] + torso_rotation @ self.offset
        world_vec = self.directions @ camera_rotation.T
        self.geomids[self.left_visible], self.dist[self.left_visible] = self._ray_hits(
            model, data, origin, world_vec[self.left_visible], torso)
        n = len(self.dist)
        axial = self.dist * self.directions[:, 0]
        candidates = (self.left_visible & (self.geomids >= 0) & (self.dist >= self.min_ray_distance)
                      & (axial >= CAMERA_RANGE_M[0]) & (axial <= CAMERA_RANGE_M[1]))
        # In the parallel right eye a left-eye hit is shifted towards +Y.
        right_hit = self.directions * self.dist[:, None]
        right_hit[:, 1] += STEREO_BASELINE_M
        in_right_fov = np.all(np.abs(right_hit[:, 1:]) <= right_hit[:, :1] * self.eye_tangents, axis=1)
        indices = np.flatnonzero(candidates & in_right_fov)
        raw = np.full(n, np.nan)
        if indices.size:
            right_dist = np.linalg.norm(right_hit[indices], axis=1)
            right_vectors = right_hit[indices] / right_dist[:, None]
            right_origin = origin - STEREO_BASELINE_M * camera_rotation[:, 1]
            rays = np.ascontiguousarray(right_vectors @ camera_rotation.T)
            right_ids, actual = self._ray_hits(model, data, right_origin, rays, torso)
            # Only accept the same 3D point, rejecting a foreground occluder in the right view.
            overlap = (right_ids >= 0) & (np.abs(actual - right_dist) <= 1e-5)
            visible = indices[overlap]
            raw[visible] = axial[visible]
        self.latest_raw = quantize_depth_m(raw.reshape(self.shape))
        self.latest_input = self.preprocess(self.latest_raw)
        self.sample_time_s = float(data.time)
        self.frames_captured += 1
        self.exposure_buffer.append((self.sample_time_s, self.latest_raw, self.latest_input))
        if self.on_frame is not None:
            self.on_frame(self, origin, camera_rotation)

    def preprocess(self, raw):
        # Saturate the range available to the encoder before mixing pixels across an edge.
        far = self.depth_range[1]
        image = np.minimum(np.nan_to_num(raw[18:, 16:-16], nan=far), far)
        for axis in (0, 1):
            pads = [(0, 0), (0, 0)]
            pads[axis] = (1, 1)
            windows = np.lib.stride_tricks.sliding_window_view(np.pad(image, pads, mode="reflect"), 3, axis=axis)
            image = windows @ self.kernel
        return np.clip(image / far, 0, 1).astype(np.float32)

    def capture(self, model, data, torso):
        self.update(model, data, torso)
        delivered_time_s, delivered_raw, delivered_input = self.exposure_buffer[0]
        if self.last_inference_time_s == delivered_time_s:
            self.held_inferences += 1
        self.last_inference_time_s = delivered_time_s
        self.delivered_time_s = delivered_time_s
        self.delivered_raw = delivered_raw
        self.delivered_input = delivered_input
        # Keep the raw frame consumed by the actor available to the session camera export.
        self.last_axial_m = delivered_raw
        return delivered_input

    def report(self):
        return {
            "model": "mujoco_geometric_stereo_on_policy_rays", "reference_profile_px": [640, 480],
            "ray_query": "mj_ray",
            "physical_working_axial_range_m": list(CAMERA_RANGE_M), "depth_unit_m": DEPTH_UNIT_M,
            "stereo_baseline_m": STEREO_BASELINE_M, "nominal_vga_eye_fov_deg": [DEPTH_VGA_HFOV_DEG, DEPTH_VGA_VFOV_DEG],
            "policy_grid_px": list(self.shape[::-1]), "policy_grid_fov_deg": self.fov_deg.tolist(),
            "mount_parent": "torso_link", "nominal_mount_xyz_m": self.offset.tolist(),
            "nominal_mount_quat_wxyz": self.quat.tolist(), "encoder_saturation_m": self.depth_range[1],
            "capture_hz": CAPTURE_HZ, "inference_hz": 1 / self.policy_period,
            "exposure_delay_frames": self.delay_exposures,
            "nominal_exposure_delay_s": self.delay_exposures / CAPTURE_HZ,
            "frames_captured": self.frames_captured, "inferences_reusing_previous_exposure": self.held_inferences,
            "last_consumed_frame_time_s": self.last_inference_time_s,
            "assumed_transport_latency_s": self.delay_exposures / CAPTURE_HZ,
            "unmodeled": ["device_specific_calibration", "texture_and_reflectance", "stereo_matching_noise",
                          "exposure_and_usb_latency", "frame_drops"],
        }
