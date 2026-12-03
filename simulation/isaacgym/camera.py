# Author: Codex (IIC)
"""Read the native Isaac Gym RGB-D camera at the current G1 pose."""

import math
from pathlib import Path

from isaacgym import gymapi
import numpy as np

from g1stairs.camera.simulated import MAX_M, MIN_M, SCALE_M, encode_depth, write_head_frame
from g1stairs.session import create_part, run_path, write_json


WIDTH, HEIGHT = 424, 240
FRAME = "isaac_head_depth_optical"
MOUNT_LINK = "torso_link"


class HeadCamera:
    def __init__(self, robot):
        self.gym, self.sim = robot.gym, robot.sim
        self.env = robot.envs[0]
        self.model = Path(robot.cfg.asset.file).stem
        # The head is a fixed child of the torso. PhysX retains this rigid body
        # above all three revolute waist joints when it collapses fixed links.
        torso = self.gym.find_actor_rigid_body_handle(self.env, robot.actor_handles[0], MOUNT_LINK)
        if torso < 0:
            raise RuntimeError(f"Missing {MOUNT_LINK} in the articulated G1 camera mount.")
        props = gymapi.CameraProperties()
        props.width, props.height = WIDTH, HEIGHT
        props.horizontal_fov = math.degrees(2 * math.atan(WIDTH / HEIGHT * math.tan(math.radians(31))))
        props.near_plane, props.far_plane = 0.05, 10.0
        self.handle = self.gym.create_camera_sensor(self.env, props)
        if self.handle < 0:
            raise RuntimeError("Isaac Gym could not create the RGB-D camera. Check the Vulkan graphics device.")
        # Use Gym's look-at convention to define a +X forward, 28-degree
        # downward optical axis in the link frame. FOLLOW_TRANSFORM tracks roll too.
        self.gym.set_camera_location(self.handle, self.env, gymapi.Vec3(0, 0, 0),
                                     gymapi.Vec3(1, 0, -math.tan(math.radians(28))))
        mount = self.gym.get_camera_transform(self.sim, self.env, self.handle)
        # The neutral torso origin in g1_29dof.urdf is 0.054 m above the
        # pelvis, preserving the inspection camera's original neutral height.
        mount.p = gymapi.Vec3(0.095, 0, 0.38)
        self.gym.attach_camera_to_body(self.handle, self.env, torso, mount, gymapi.FOLLOW_TRANSFORM)

    def capture(self, world, runs_dir, name):
        directory = run_path(runs_dir, name) / "depth"
        status = world.status()
        # The headless GPU pipeline can advance without synchronizing host-side
        # body transforms. The renderer needs the completed PhysX step.
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        get_image = self.gym.get_camera_image
        rgba = get_image(self.sim, self.env, self.handle, gymapi.IMAGE_COLOR).reshape(HEIGHT, WIDTH, 4)
        # Preview 4 returns negative optical-axis distance in metres.
        axial_m = -get_image(self.sim, self.env, self.handle, gymapi.IMAGE_DEPTH).reshape(HEIGHT, WIDTH)
        z16 = encode_depth(axial_m)
        projection = np.array(self.gym.get_camera_proj_matrix(self.sim, self.env, self.handle))
        view = np.array(self.gym.get_camera_view_matrix(self.sim, self.env, self.handle))
        world_from_camera = np.linalg.inv(view.T)
        intrinsics = {"width": WIDTH, "height": HEIGHT, "fx": float(abs(projection[0, 0]) * WIDTH / 2),
                      "fy": float(abs(projection[1, 1]) * HEIGHT / 2),
                      "cx": (WIDTH - 1) / 2, "cy": (HEIGHT - 1) / 2,
                      "distortion": "none", "coefficients": []}
        calibration = {"source_frame": FRAME, "frame_id": "sim_world", "ground_z_m": 0.,
                       "rotation": (world_from_camera[:3, :3] @ np.diag([1, -1, -1])).tolist(),
                       "translation_m": world_from_camera[:3, 3].tolist(), "source": "isaac_gym_view_matrix",
                       "pose": "live_simulation"}
        manifest = {"source": "isaac_gym_head_camera", "model": f"unitree_{self.model}", "frame_id": FRAME,
                    "mount_link": MOUNT_LINK,
                    "clock_domain": "host_monotonic_ns", "encoding": "Z16", "dtype": "uint16",
                    "depth_scale_m": SCALE_M, "invalid_depth_code": 0, "frame_count": 1,
                    "frame_number_source": "recorder_sequence", "intrinsics": intrinsics,
                    "valid_axial_range_m": [MIN_M, MAX_M], "terrain": status["terrain"]}
        info = {key: status[key] for key in (
            "sim_time_s", "pose_epoch", "mode", "terrain", "fsm_id", "controller_backend", "paused")}
        valid = z16[z16 > 0]
        info.update(directory=str(directory), inspection_camera={
            "name": FRAME, "rgb_file": "rgb.png", "raw_depth_file": "frames/000000.npy",
            "depth_shape": list(z16.shape), "depth_scale_m": SCALE_M, "valid_pixels": int(valid.size),
            "valid_fraction": valid.size / z16.size,
            "min_axial_m": float(valid.min() * SCALE_M) if valid.size else None,
            "max_axial_m": float(valid.max() * SCALE_M) if valid.size else None,
        }, policy_camera={"status": "unused_by_controller"})
        with create_part(runs_dir, name, "depth", manifest) as out:
            write_head_frame(out, rgba[:, :, :3], z16, calibration, world.truth, status["sim_time_s"])
            write_json(out / "capture.json", info)
        return info
