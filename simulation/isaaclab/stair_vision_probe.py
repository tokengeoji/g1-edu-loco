# Author: Codex (IIC)
"""Matched frozen-policy depth interventions before the first physical stair contact."""
import argparse
from copy import copy

from simulation.isaaclab.stair_lane_layout import render_offsets
from collections import defaultdict
from hashlib import file_digest, sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODES = ("normal", "masked", "swapped", "sham")
DISTANCES = {"near": .65, "far": 1.05}
LANDMARK = "foremost enabled sole collider point in foot-link coordinates; lowest tied vertices averaged"


def cases(kind="up"):
    rows = []
    for seed in (113, 249):
        rng = Random(seed)
        reset = dict(x_m=rng.uniform(-.02, .02), y_m=0., yaw_rad=rng.uniform(-.015, .015))
        for distance, mode in product(DISTANCES, MODES):
            rows.append(dict(pair_id=f"{kind}-{seed}-{distance}", mode=mode, distance=distance, seed=seed,
                             course=kind, rise_m=.20, going_m=.275, first_riser_x_m=DISTANCES[distance],
                             first_tread_z_m=.20 if kind == "up" else .60,
                             start_surface_z_m=0. if kind == "up" else .80, landmark=LANDMARK, reset_delta=reset))
    Random(444).shuffle(rows)
    for slot, row in enumerate(rows):
        row.update(slot=slot, case_id=f"{row['pair_id']}-{row['mode']}", first_stair_contact=None,
                   first_riser_collision=None)
    return rows


def toe_landmarks(feet):
    result = []
    for shapes in feet:
        points = []
        for linear, shift, size, sphere in shapes:
            if sphere:
                points.append(shift + np.array([size * np.linalg.norm(linear[0]), 0., 0.]))
            else:
                points.extend((np.array(corner) * size) @ linear + shift for corner in product((-1, 1), repeat=3))
        xyz = np.asarray(points)
        leading = xyz[xyz[:, 0] > np.max(xyz[:, 0]) - 1e-6]
        result.append(leading[leading[:, 2] < np.min(leading[:, 2]) + 1e-6].mean(axis=0))
    return np.asarray(result)


def arr(x):
    return x.detach().cpu().numpy()


def digest(data):
    return sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


class PhysicsTrace:
    def __init__(self, env, rows):
        from simulation.isaaclab.stair_vector_env import read_sole_shapes
        self.rows = rows
        self.data = defaultdict(list)
        self.toes = env.lanes_t.new_tensor(toe_landmarks(read_sole_shapes(env.stage, env.robot_prim_path)))
        self.measure(env, env.active.copy(), np.zeros((len(rows), 2)))

    def measure(self, env, admitted, loads):
        from isaaclab.utils.math import quat_apply
        pose = env.state["foot_pose"]
        offset = self.toes.expand(*pose.shape[:-1], 3)
        point = arr(pose[..., :3] + quat_apply(pose[..., 3:], offset))
        self.data["physics_tick"].append(env.tick)
        self.data["active"].append(admitted.copy())
        self.data["foot_x"].append(point[..., 0].copy())
        self.data["foot_z"].append(point[..., 2].copy())
        self.data["sole_load_n"].append(loads)
        self.data["foot_grounded"].append(loads > 1.)
        self.data["torso_x"].append(arr(env.state["torso_pose"][:, 0]).copy())

    def targets(self, targets):
        pass

    def reject(self, lane, rejection):
        self.rows[lane]["rejected_tick"] = rejection["candidate_tick"]

    def substep(self, env, admitted, action_tick, requested, applied, contacts, nonfoot, heading, contact_points):
        from simulation.isaaclab.stair_contacts import FOOT_NAMES, MIN_TOP_NORMAL_Z
        from simulation.isaaclab.stair_vision_metrics import contact_order
        loads = np.zeros((len(self.rows), 2))
        for lane, body, surface, raw in contact_points:
            for point in raw[raw[:, 0] > 0.]:
                foot = int(body) if body < len(FOOT_NAMES) else None
                if foot is not None:
                    loads[lane, foot] += max(0., float(point[0] * point[6]))
                course = env.courses[lane]
                flight = course.up_treads + course.down_treads
                kind = "nonfoot" if foot is None else ("top" if point[6] >= MIN_TOP_NORMAL_Z else "side")
                # A descending shoe can strike the lip of the elevated approach
                # before it reaches the first lower tread. Ordinary support on
                # that platform is part of level walking and precedes the event.
                approach_lip = (course.kind == "down" and surface == course.approach_name and kind != "top"
                                and abs(float(point[1]) - course.truth["start_x_m"]) <= .02)
                if surface not in flight and not approach_lip:
                    continue
                event = dict(tick=env.tick, foot=foot, link=env.terrain_sensor_links[body],
                             surface=surface, kind=kind, force_n=float(point[0]), point_w=point[1:4].tolist(),
                             normal_w=point[4:7].tolist())
                row = self.rows[lane]
                first = row["first_stair_contact"]
                if first is None or first["tick"] == env.tick:
                    row.setdefault("first_stair_contacts", []).append(event)
                    row["first_stair_contact"] = event if first is None else min(first, event, key=contact_order)
                if (surface == flight[0] or approach_lip) and kind in ("side", "nonfoot"):
                    prior = row["first_riser_collision"]
                    row["first_riser_collision"] = event if prior is None else min(prior, event, key=contact_order)
        self.measure(env, admitted, loads)


def probe(args):
    import torch
    from simulation.isaaclab.stair_course import Course
    from simulation.isaaclab.stair_env import spawn_course
    from simulation.isaaclab.stair_smoke import USD, json_value
    from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
    from simulation.isaaclab.stair_vector_env import StairVectorEnv
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    rows = cases(args.course)
    n = len(rows)
    # In all physical and render-only lanes, world X is course X.
    courses = [Course(row["course"], row["rise_m"], going_m=row["going_m"], approach_m=row["first_riser_x_m"]) for row in rows]
    native, sham, swapped = (VectorStairInputs(args.model, n, args.device) for _ in range(3))
    env = StairVectorEnv(courses, native.cfg, USD, args.device,
                         camera_factory=lambda cfg, count, device: VectorStairDepth(count, cfg, device))
    own, other = [], []
    for i, (row, course) in enumerate(zip(rows, courses)):
        own.append(spawn_course(n + i, copy(course))[0])
        far = "far" if row["distance"] == "near" else "near"
        other.append(spawn_course(2 * n + i, Course(row["course"], row["rise_m"], going_m=row["going_m"],
                                                    approach_m=DISTANCES[far]))[0])
    shifts = [None, render_offsets(env.lanes_t, n, 1, own), render_offsets(env.lanes_t, n, 2, other)]
    env.reset(reset_profile="release", reset_deltas=[row["reset_delta"] for row in rows])
    state = env.state["root"].clone()
    state[:, 1] -= env.lanes_t
    initial = arr(torch.cat((state, env.state["q"], env.state["dq"]), dim=1))
    for row, vector in zip(rows, initial):
        row["initial_state"] = vector.tolist()
        row["initial_state_sha256"] = digest(vector)
    model_path = args.checkpoint.resolve(strict=True)
    with model_path.open("rb") as f:
        checksum = file_digest(f, "sha256").hexdigest()
        if checksum != args.checkpoint_sha256:
            raise ValueError("Pinned checkpoint digest differs from requested weights")
        f.seek(0)
        weights = torch.load(f, map_location="cpu", weights_only=True)
    torch.set_num_threads(1)
    actor = StairMeanPolicy().to(args.device).eval().requires_grad_(False)
    actor.load_state_dict(weights["mean_policy"], strict=True)
    modes = env.indices.new_tensor([MODES.index(row["mode"]) for row in rows], dtype=torch.long)
    ids = torch.arange(n, device=args.device)
    trace = PhysicsTrace(env, rows)
    actions = defaultdict(list)
    exposures = defaultdict(list)
    args.output.mkdir(parents=True, exist_ok=False)

    def capture(world):
        if not world.active.any() or not native.exposure_due(world.tick):
            return
        exposures["exposure_tick"].append(world.tick)
        for inputs, shift, label in zip((native, sham, swapped), shifts, ("native", "sham", "swapped")):
            pose = world.state["torso_pose"].clone()
            if shift is not None:
                pose[:, 1:3] += shift
            axial, meta = world.camera.read(world.sim, pose)
            _, frame = inputs.capture(axial, world.tick)
            exposures[label + "_frame"].append(arr(frame).copy())
            exposures[label + "_valid_pixels"].append(arr(meta["valid_pixels"]).copy())
            exposures[label + "_render_ids"].append(arr(meta["render_frame_ids"]).copy())

    with torch.inference_mode():
        capture(env)
        for _ in range(250):  # Five simulated seconds, spanning the first riser in both test distances.
            signals = env.observe()
            body, native_depth = native.observe(env.tick, **signals)
            sham_body, sham_depth = sham.observe(env.tick, **signals)
            swapped_body, opposite_depth = swapped.observe(env.tick, **signals)
            if not torch.equal(body, sham_body) or not torch.equal(body, swapped_body):
                raise RuntimeError("Body input diverged between within-state counterfactuals")
            inputs = (native_depth, torch.ones_like(native_depth), opposite_depth, sham_depth)
            cf = torch.stack([actor(body, depth) for depth in inputs], dim=1)
            actual = cf[ids, modes]
            for policy in (native, sham, swapped):
                policy.record_actions(actual)
            actions["policy_physics_tick"].append(env.tick)
            actions["command"].append(arr(signals["command"]).copy())
            actions["policy_active"].append(env.active.copy())
            actions["raw_action"].append(arr(actual).copy())
            actions["counterfactual_actions"].append(arr(cf[:, :3]).copy())
            actions["sham_actions"].append(arr(cf[:, 3]).copy())
            actions["native_actions"].append(arr(cf[:, 0]).copy())
            actions["depth_history_frame_ticks"].append(native.depth_frame_ticks)
            for label, history in zip(("native", "sham", "swapped"), (native_depth, sham_depth, opposite_depth)):
                actions[label + "_depth_sha256"].append([digest(x) for x in arr(history)])
            env.advance(actual, after_substep=capture, trace=trace)
            if not env.active.any():
                break
    for i, row in enumerate(rows):
        row.update(end_tick=int(env.accepted_ticks[i]), outcome=env.terminations[i] or "horizon",
                   terminal_guard=env.trackers[i].forbidden_contact)
    output = args.output / "results.npz"
    np.savez_compressed(output, **{key: np.asarray(values) for group in (trace.data, actions, exposures)
                                  for key, values in group.items()})
    receipt = dict(dt_s=.002, landmark=LANDMARK, checkpoint_sha256=checksum, checkpoint_name=model_path.name,
                   checkpoint_ppo_updates=weights["progress"]["ppo_updates"], seed=444, lanes=rows,
                   modes=MODES, toe_landmarks_foot_local_m=arr(trace.toes).tolist(),
                   depth_source="synchronized native RTX stereo re-render at recipient pose in robot-free copies of its own and opposite-distance courses",
                   masked_value=1., command_schedule="fixed (0,0,0) for first 1s, then (0.5,0,0) until course finish",
                   max_physics_ticks=2500, simulation_ticks=env.tick,
                   capture_order=["native", "sham", "swapped"], inactive_frames_excluded_by="active and policy_active",
                   applied_action="frozen deterministic student mean", camera_width=64, camera_height=36)
    with output.open("rb") as stream:
        receipt["results_sha256"] = file_digest(stream, "sha256").hexdigest()
    (args.output / "manifest.json").write_text(json.dumps(json_value(receipt), indent=2, allow_nan=False) + "\n")
    print("PROBE_COMPLETE", args.output, [(r["case_id"], r["outcome"]) for r in rows], flush=True)


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", choices=("up", "down"), default="up")
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.device != "cuda:0" or not args.enable_cameras or not args.headless:
        parser.error("Use cuda:0 with headless RTX cameras")
    app = AppLauncher(args).app
    try:
        probe(args)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
