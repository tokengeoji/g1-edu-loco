# Author: Codex (IIC)
"""Exercise policy observation semantics on deterministic, non-physical fixtures and fixed SIM geometry."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from simulation.policy.prepare import DEFAULT_MODEL
from simulation.policy.rollout import HeadDepth, JOINTS, SIGNS, StairPolicy, VirtualG1
from simulation.policy.upstream.replay_trace import AuthorInference, checked_module

MAPPING_SHA = "f77227883bf202f747df6f1fa9d832c012a568e9c6301ca8e5f6f8866fd25b9c"


def history_fixture(policy, author):
    actor = policy.actor
    tap = Mock(wraps=actor)
    policy.actor = tap
    body = []
    images = []
    maximum = np.zeros(3)
    last = np.zeros(29, dtype=np.float32)
    grid = np.arange(18 * 32).reshape(18, 32)
    for tick in range(42):
        values = [np.sin(np.arange(dim) + tick * 0.03 + group).astype(np.float32)
                  for group, dim in enumerate((3, 3, 3, 29, 29))]
        image = (((grid + tick * 43) % 577) / 577).astype(np.float32)
        images.append(image)
        values_scaled = [v * s for v, s in zip([*values, last], (0.25, 1., 1., 1., 0.05, 1.))]
        body.append(values_scaled)
        action = policy.action(*values, image, tick / 50.)
        expected = np.concatenate([body[max(tick - k, 0)][group] for group in range(6)
                                   for k in range(7, -1, -1)])
        indices = [max(tick - k, 0) for k in range(35, -1, -5)]
        stack = np.stack([images[i] for i in indices])
        np.testing.assert_array_equal(policy.last_encoder_input[0], stack)
        np.testing.assert_array_equal(policy.last_frame_times_s, np.asarray(indices) / 50.)
        actor_input = next(iter(tap.run.call_args.args[1].values()))[0]
        np.testing.assert_array_equal(expected, actor_input[:768])
        maximum = np.maximum(maximum, author.compare(stack, expected, actor_input[768:], actor_input, action))
        last = action.copy()
    return maximum.tolist()


def geometry_fixture(cfg):
    camera_cfg = dict(cfg["scene"]["camera"], offset=dict(pos=(0.,0.,0.), rot=(1.,0.,0.,0.)))
    camera = HeadDepth(camera_cfg)
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body name="torso" pos="0 0 .5"><freejoint/>
        <geom type="sphere" size=".01"/></body>
        <geom type="box" pos="1.2 0 .25" size=".2 1 .25"/>
        <geom type="box" pos="1.8 0 .5" size=".4 1 .5"/>
        </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera.capture(model, data, model.body("torso").id)
    expected = [1.4, 1.]
    observed = camera.last_axial_m[[14, 19], 32]
    np.testing.assert_allclose(observed, expected, atol=1e-6, rtol=0)
    # Non-constant metric image distinguishes crop axis, upper clipping, Gaussian strength and boundary.
    raw = np.arange(36 * 64, dtype=np.float32).reshape(36, 64) / 640
    raw[20, 20] = np.nan
    patch = np.pad(np.clip(np.nan_to_num(raw[18:36,16:48], nan=2.5), 0, 2.5), 1, mode="reflect")
    vector = np.array([np.exp(-0.5), 1., np.exp(-0.5)])
    kernel = np.outer(vector, vector) / np.sum(vector)**2
    ref = np.array([[np.sum(patch[y:y+3,x:x+3] * kernel)/2.5 for x in range(32)] for y in range(18)])
    err = float(np.max(np.abs(ref-camera.preprocess(raw))))
    np.testing.assert_allclose(camera.preprocess(raw), ref, rtol=0, atol=1e-6)
    return dict(first_riser_axial_m=float(observed[1]), second_riser_axial_m=float(observed[0]),
                preprocess_max_abs=err)


def check_mapping(cfg, xml, path):
    robot = VirtualG1(xml, "stairs", cfg, {})
    source = checked_module(path, MAPPING_SHA, "author_robot_cfgs").G1_29Dof_TorsoBase
    np.testing.assert_array_equal(source.sim_joint_names, JOINTS)
    np.testing.assert_array_equal(source.joint_signs, SIGNS)
    for i, sdk in enumerate(source.joint_map):
        assert source.real_joint_names[sdk] == JOINTS[i]
        assert robot.model.actuator_trnid[robot.motor[i], 0] == robot.model.joint(JOINTS[i]).id
    # Small distinct offsets test all sign directions; 45 degree roll tests nonidentity body level.
    offset = np.arange(1, 30) * 1e-5
    robot.data.qpos[3:7] = [np.cos(np.pi/8), np.sin(np.pi/8), 0, 0]
    robot.data.qpos[robot.qidx] += offset
    robot.data.qvel[robot.vidx] = offset * 2
    mujoco.mj_forward(robot.model, robot.data)
    policy = Mock()
    policy.action.return_value = offset
    target, _ = robot.observe(policy, np.zeros(3))
    _, gravity, _, joint, speed = policy.action.call_args.args[:5]
    np.testing.assert_allclose(joint, offset * source.joint_signs, atol=1e-12)
    np.testing.assert_array_equal(speed, 2 * offset * source.joint_signs)
    np.testing.assert_allclose(target, (robot.default + robot.action_scale * offset) * source.joint_signs)
    # Waist offsets perturb the torso too; evaluate the quaternion fixture with waist offsets reset.
    robot.data.qpos[robot.qidx] = robot.default * SIGNS
    mujoco.mj_forward(robot.model, robot.data)
    robot.observe(policy, np.zeros(3))
    gravity = policy.action.call_args.args[1]
    np.testing.assert_allclose(gravity, [0., -np.sqrt(.5), -np.sqrt(.5)], atol=1e-8)
    return dict(joints=len(JOINTS), mapping_source_sha256=MAPPING_SHA, gravity_rotated_torso=gravity.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("loader", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--xml", type=Path, default=Path("/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml"))
    args = parser.parse_args()
    policy = StairPolicy(args.model)
    author = AuthorInference(args.loader, args.model)
    errors = history_fixture(policy, author)
    print(json.dumps(dict(fixture_inferences=42, embedding_max_abs=errors[0], actor_input_max_abs=errors[1],
                          action_max_abs=errors[2], atol=1e-5, geometry=geometry_fixture(policy.cfg),
                          mapping=check_mapping(policy.cfg, args.xml, args.mapping)), indent=2))
