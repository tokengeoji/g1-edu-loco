# Author: Codex (IIC)
"""Export a self-contained final inference and its final candidate step from a complete episode."""
import argparse
from pathlib import Path

import numpy as np


def export(folder, destination):
    with np.load(folder/"policy_steps.npz") as policy, np.load(folder/"physics_steps.npz") as physics, \
            np.load(folder/"depth_frames.npz") as depth, np.load(folder/"commands.npz") as command:
        index = int(physics["inference_id"][-1])
        ids = policy["frame_id"][index]
        step = physics["physics_step"][-1]
        rows = physics["contact_step"] == step
        data = dict(run_id=folder.name, physics_step=step, joint_names=command["joint_names"],
                    frame_id=ids, exposure_s=depth["exposure_s"][ids], raw_axial_m=depth["raw_axial_m"][ids])
        for key in ("time_s", "inference_id", "frame_age_s", "raw_body", "normalized_body", "body_history",
                    "encoder_input", "embedding", "actor_input", "previous_action", "action"):
            data[key] = policy[key][index]
        for key in ("mapped_target_rad", "applied_target_rad", "position_clipped_rad", "raw_policy_target_rad"):
            data[key] = command[key][index]
        for key in ("time_pre_s", "time_post_s", "accepted", "q_pre_rad", "dq_pre_rad_s", "q_post_rad",
                    "dq_post_rad_s", "torque_requested_nm", "torque_applied_nm", "torque_actual_nm",
                    "position_margin_rad", "velocity_margin_rad_s", "body_xyz_m", "body_quat_wxyz",
                    "foot_clearance_m", "foot_contact"):
            data[key] = physics[key][-1]
        for key in ("contact_geom", "contact_pos_m", "contact_frame_world", "contact_wrench_local"):
            data[key] = physics[key][rows]
        data["geom_names"] = physics["geom_names"]
        with destination.open("xb") as f:
            np.savez_compressed(f, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.episode, args.destination)
