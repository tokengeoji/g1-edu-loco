# Author: Codex (IIC)
"""Drive the guarded 5 cm lab course with the paper's released ONNX inference code."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from simulation.policy.prepare import DEFAULT_MODEL, FILES, verify
from simulation.policy.rollout import JOINTS, OBS_NAMES, StairPolicy, run

LOADER_SHA256 = "111d8777abaaf6df4aff9bab41f939998107b0d6443d7278cadcf79b60cbd15c"
ROBOT_XML = Path("/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml")


class PaperPolicy(StairPolicy):
    """Use the released action for control and compare the lab inference on the same input."""

    def __init__(self, model_path, released):
        super().__init__(model_path)
        self.released = released
        self.observations = 0
        self.max_difference = 0.

    def action(self, *inputs):
        lab_action = super().action(*inputs)
        proprio = np.concatenate([np.stack(self.histories[key]).ravel() for key in OBS_NAMES])
        observation = np.concatenate((proprio, self.last_encoder_input.ravel()))[None]
        action = self.released(torch.from_numpy(observation)).detach().cpu().numpy()[0]
        if action.shape != (len(JOINTS),) or not np.isfinite(action).all():
            raise ValueError("Invalid output from the released actor")
        self.max_difference = max(self.max_difference, float(np.max(np.abs(action - lab_action))))
        self.observations += 1
        self.prev = action
        return action


def compare(loader_path, model_path, recorded_run):
    verify(loader_path.read_bytes(), LOADER_SHA256)
    spec = importlib.util.spec_from_file_location("paper_onnxer", loader_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    released = module.load_parkour_onnx_model(
        str(model_path / "exported"), lambda obs: obs[:, 768:], (8, 18, 32), slice(0, 768)
    )

    policy = PaperPolicy(model_path, released)
    reference = json.loads(recorded_run.read_text())
    course = reference["course"]
    settings = dict(steps=course["step_count"], step_height=course["riser_height_m"],
                    step_depth=course["going_m"], approach_m=course["start_x_m"])
    args = argparse.Namespace(xml=ROBOT_XML, terrain="stairs", terrain_settings=settings, viewer=False,
                              output=None, speed=reference["speed_m_s"], seconds=12)
    result = run(args, trace=None, policy=policy)
    if not result["hardware_qualified_landing"]:
        raise RuntimeError(f"Paper-driven lab trial ended with {result['outcome']}")
    first_contacts = {str(k): v for k, v in result["first_tread_top_contact_s"].items()}
    if (result["sim_time_s"] != reference["sim_time_s"] or result["course"] != course or
            first_contacts != reference["first_tread_top_contact_s"] or
            not np.allclose(result["last_torso_xyz_m"], reference["last_torso_xyz_m"], atol=1e-7, rtol=0)):
        raise RuntimeError("Paper-driven trajectory differs from the published lab run")
    if policy.max_difference > 1e-5:
        raise RuntimeError(f"Maximum actor difference exceeded 1e-5: {policy.max_difference}")
    return dict(author_source="project-instinct/InstinctLab@de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057",
                onnx_loader_sha256=LOADER_SHA256, release_sha256=FILES, observations=policy.observations,
                actions_per_observation=len(JOINTS), max_absolute_raw_action_difference=policy.max_difference,
                comparison_tolerance=1e-5, observation_source="lab MuJoCo 5 cm stairs",
                simulated_actions_from="paper ONNX loader", physical_robot_tested=False,
                lab_mujoco={key: result[key] for key in ("outcome", "sim_time_s", "last_torso_xyz_m",
                            "first_tread_top_contact_s", "course", "hardware_qualified_landing", "hardware_limits")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("loader", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--recorded-run", type=Path,
                        default=Path("/workspace/docs/experiments/2026-12-07-stair-policy/policy-sample/result.json"))
    args = parser.parse_args()
    print(json.dumps(compare(args.loader, args.model, args.recorded_run), indent=2))
