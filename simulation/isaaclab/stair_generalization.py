# Author: Codex (IIC)
"""Matched simulator stress trials for a frozen G1 stair policy."""
import argparse
from collections import deque
from copy import copy
import json
from pathlib import Path
from random import Random
import subprocess
import sys

import numpy as np

from simulation.isaaclab.stair_course import COLLIDER_TOLERANCE_M, Course, GAIT_RULE_ID, KINDS, LANDING, UPPER

FACTORS = ("rises", "goings", "irregular", "low_friction", "high_friction", "depth_delay", "occlusion")
# Both sets sum to exactly the control flight height and run; per-step order is shuffled by trial seed.
RISES = (.10, .12, .18, .20)
GOINGS = (.251, .266, .284, .299)
BASE_RISE = .15
BASE_GOING = .275
DELAY_EXPOSURES = 2
OCCLUSION_ROWS = (23, 33)
OCCLUSION_COLUMNS = (26, 38)


def trial_plan(directions, factors, repeats, seed):
    if not directions or not factors or repeats < 1:
        raise ValueError("At least one direction, factor and repeat required")
    if len(set(factors)) != len(factors) or len(set(directions)) != len(directions):
        raise ValueError("Duplicate factor or direction")
    rows = []
    for repeat in range(repeats):
        for direction in directions:
            key = f"{seed}/{repeat}/{direction}"
            rng = Random(key)
            offset = dict(x_m=rng.uniform(-.02, .02), y_m=rng.uniform(-.01, .01), yaw_rad=rng.uniform(-.03, .03))
            for factor in factors:
                rows.append(dict(id=f"{direction}/{repeat}/{factor}", seed=key, slot=len(rows), course=direction,
                                 factor=factor, reset_delta=offset))
    return rows


class StressCourse(Course):
    def __init__(self, row, treatment):
        super().__init__(row["course"], BASE_RISE, going_m=BASE_GOING)
        factor = row["factor"] if treatment else "control"
        self.terrain_static_friction, self.terrain_dynamic_friction = {
            "low_friction": (.60, .50), "high_friction": (1.30, 1.15),
        }.get(factor, (1.,1.))
        self.expected_heights = {}
        self.expected_goings = {}
        boxes = {box["name"]: box for box in self.boxes}
        for direction, flight in [("ascent", self.up_treads), ("descent", self.down_treads)]:
            if not flight:
                continue
            rng = Random(f"{row['seed']}/{direction}")
            heights = rng.sample(RISES, len(RISES))
            goings = rng.sample(GOINGS, len(GOINGS))
            if factor not in ("rises", "irregular"):
                heights = [BASE_RISE] * len(flight)
            if factor not in ("goings", "irregular"):
                goings = [BASE_GOING] * len(flight)
            self.expected_heights[direction] = heights
            self.expected_goings[direction] = goings
            if factor not in ("rises", "goings", "irregular"):
                continue
            first = boxes[flight[0]]
            x = first["pos"][0] - first["size"][0]
            z = 0. if direction == "ascent" else self.steps * BASE_RISE
            for name, rise, going in zip(flight, heights, goings):
                b = boxes[name]
                bottom = b["pos"][2] - b["size"][2]
                z += rise if direction == "ascent" else -rise
                b["pos"][0], b["size"][0] = x + going / 2, going / 2
                b["pos"][2], b["size"][2] = (z + bottom) / 2, (z - bottom) / 2
                x += going
        self._edges = np.asarray([b["pos"][0] + b["size"][0] for b in self.boxes])
        self._heights = np.asarray([b["pos"][2] + b["size"][2] for b in self.boxes])

    @staticmethod
    def measure_colliders(stage, paths, course, lane_y, *, lane_z=0.):
        """Measure each flight against its own per-step heights with the production USD verifier."""
        from simulation.isaaclab.stair_course import measure_tread_colliders

        flights = []
        for direction, names in (("ascent", course.up_treads), ("descent", course.down_treads)):
            if names:
                view = copy(course)
                view.rise_m = course.expected_heights[direction]
                if direction == "ascent":
                    view.down_treads = ()
                else:
                    view.up_treads = ()
                placement = {"lane_z": lane_z} if lane_z else {}
                flights.append(measure_tread_colliders(stage, paths, view, lane_y, **placement))
        if len(flights) == 1:
            return flights[0]
        up, down = flights
        combined = dict(up, descent_drops_m=down["descent_drops_m"],
                        tread_count=up["tread_count"] + down["tread_count"])
        for key in ("tread_depth_range_m", "width_range_m", "adjacent_edge_spacing_range_m"):
            combined[key] = [min(up[key][0], down[key][0]), max(up[key][1], down[key][1])]
        return combined

    def metadata(self):
        data = super().metadata()
        data.update(geometry_profile="heldout-matched-stress-v1", assigned_rises_m=self.expected_heights,
                    assigned_goings_m=self.expected_goings, static_friction=self.terrain_static_friction,
                    dynamic_friction=self.terrain_dynamic_friction)
        return data


def physical_receipt(env, lane, course):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    transforms = UsdGeom.XformCache()
    surfaces = {}
    for name in course.surface_names:
        prim = env.stage.GetPrimAtPath(f"/World/Course{lane}/{name}/geometry/mesh")
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        if not material or not prim.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError(f"Missing bound collision material at {prim.GetPath()}")
        props = UsdPhysics.MaterialAPI(material.GetPrim())
        coefficients = [props.GetStaticFrictionAttr().Get(), props.GetDynamicFrictionAttr().Get()]
        if not np.allclose(coefficients, [course.terrain_static_friction, course.terrain_dynamic_friction], atol=1e-6, rtol=0):
            raise ValueError(f"Unexpected terrain friction at {prim.GetPath()}")
        combine = PhysxSchema.PhysxMaterialAPI(material.GetPrim()).GetFrictionCombineModeAttr().Get()
        half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
        matrix = transforms.GetLocalToWorldTransform(prim)
        lo, hi = [np.asarray(matrix.Transform(Gf.Vec3d(sign * half))) for sign in (-1, 1)]
        surfaces[name] = dict(top_z_m=float(hi[2]) - course.collider_geometry.get("lane_world_z_m", 0.), leading_x_m=float(lo[0]), trailing_x_m=float(hi[0]),
                              width_m=float(hi[1] - lo[1]), going_m=float(hi[0] - lo[0]), material=str(material.GetPath()),
                              friction_combine_mode=str(combine),
                              static_friction=coefficients[0], dynamic_friction=coefficients[1])
    for direction, flight in [("ascent", course.up_treads), ("descent", course.down_treads)]:
        if flight:
            measured = [surfaces[n]["going_m"] for n in flight]
            if not np.allclose(measured, course.expected_goings[direction], atol=COLLIDER_TOLERANCE_M, rtol=0):
                raise ValueError("Per-step physical going differs from the assigned trial")
            upper = UPPER if course.kind == "continuous" else LANDING
            start = UPPER if direction == "descent" and course.kind == "continuous" else course.approach_name
            end = upper if direction == "ascent" else LANDING
            route = [surfaces[n] for n in (start, *flight, end)]
            joints = [right["leading_x_m"] - left["trailing_x_m"] for left, right in zip(route, route[1:])]
            if not np.allclose(joints, 0., atol=COLLIDER_TOLERANCE_M, rtol=0):
                raise ValueError("Unexpected physical gap or overlap between adjacent support surfaces")
            if not np.allclose([surfaces[n]["width_m"] for n in flight], course.truth["width_m"],
                               atol=COLLIDER_TOLERANCE_M, rtol=0):
                raise ValueError("Unexpected physical tread width")
    return dict(collider_geometry=course.collider_geometry, surfaces=surfaces,
                expected_rises_m=course.expected_heights, expected_goings_m=course.expected_goings)


class SensorStress:
    """Apply acquisition-frame delay or local invalid returns before native depth preprocessing."""
    def __init__(self, factors):
        self.factors = factors
        self.frames = deque(maxlen=DELAY_EXPOSURES + 1)
        self.exposures = []

    def apply(self, native, tick):
        import torch

        if tuple(native.shape) != (len(self.factors), 36, 64) or (self.frames and tick <= self.frames[-1][0]):
            raise ValueError("Expected one native stereo exposure per lane in increasing tick order")
        self.frames.append((tick, native.clone()))
        delivered = native.clone()
        oldest_tick, oldest = self.frames[0]
        rr, cc = slice(*OCCLUSION_ROWS), slice(*OCCLUSION_COLUMNS)
        info = []
        for i, factor in enumerate(self.factors):
            source = tick
            masked = 0
            if factor == "depth_delay":
                delivered[i] = oldest[i]
                source = oldest_tick
            elif factor == "occlusion":
                masked = int(torch.isfinite(native[i, rr, cc]).sum().item())
                delivered[i, rr, cc] = float("nan")
            changed = ~(torch.eq(native[i], delivered[i]) | (native[i].isnan() & delivered[i].isnan()))
            info.append(dict(source_tick=source, changed_native_pixels=int(changed.sum().item()),
                             masked_finite_pixels=masked))
        self.exposures.append(dict(delivery_tick=tick, lanes=info))
        return delivered


def execute_arm(args, plan, treatment):
    import torch
    from isaaclab.app import AppLauncher
    from simulation.isaaclab.stair_smoke import USD, json_value, load_checkpoint_policy
    from simulation.isaaclab.stair_train import check_runtime

    checkpoint = Path(plan["checkpoint"])
    net, metadata = load_checkpoint_policy(checkpoint)
    if metadata["sha256"] != plan["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed after trial registration")
    gpu = check_runtime()
    app = AppLauncher(headless=True, enable_cameras=True, device="cuda:0").app
    from simulation.isaaclab.stair_vector_collect import evaluate_vector_rollout
    from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
    from simulation.isaaclab.stair_vector_env import StairVectorEnv

    trials = plan["trials"]
    courses = [StressCourse(row, treatment) for row in trials]
    factors = [row["factor"] if treatment else "control" for row in trials]
    sensors = SensorStress(factors)
    raw_inputs = VectorStairInputs(Path(plan["model_dir"]), len(courses), "cuda:0")

    class Inputs(VectorStairInputs):
        def capture(self, axial, tick):
            _, unmodified = raw_inputs.capture(axial, tick)
            raw, delivered = super().capture(sensors.apply(axial, tick), tick)
            delta = (delivered - unmodified).abs().flatten(1)
            counts = torch.count_nonzero(delta, dim=1).tolist()
            peaks = delta.max(dim=1).values.tolist()
            for record, count, peak in zip(sensors.exposures[-1]["lanes"], counts, peaks, strict=True):
                record.update(changed_processed_pixels=count, max_processed_depth_delta=peak)
            return raw, delivered

    class Environment(StairVectorEnv):
        def reset(self, *, reset_profile="release", reset_deltas=None):
            state = super().reset(reset_profile=reset_profile, reset_deltas=[r["reset_delta"] for r in trials])
            self.initial_torso_pose = state["torso_pose"].detach().cpu().tolist()
            return state

    torch.manual_seed(plan["seed"])
    torch.set_num_threads(1)
    inputs = Inputs(Path(plan["model_dir"]), len(courses), "cuda:0")
    env = Environment(courses, inputs.cfg, USD, "cuda:0",
                      camera_factory=lambda cfg, n, dev: VectorStairDepth(n, cfg, dev))
    physical = [physical_receipt(env, i, course) for i, course in enumerate(courses)]
    results, clocks = evaluate_vector_rollout(env, courses, net.to("cuda:0"), inputs)
    document = dict(arm=args.arm, checkpoint=metadata, gpu=gpu, optimizer_updates=0, gait_rule_id=GAIT_RULE_ID,
                    reset=env.reset_metadata, initial_torso_pose=env.initial_torso_pose, terrain=physical,
                    exposures=sensors.exposures, episodes=results, clocks=clocks)
    destination = args.output / f"{args.arm}.json"
    with destination.open("x") as stream:
        json.dump(json_value(document), stream, allow_nan=False, separators=(",", ":"))
    print(f"Sealed {len(results)} {args.arm} episodes.", flush=True)
    app.close(wait_for_replicator=False, skip_cleanup=True)


def episode_summary(ep, arm):
    support = ep["support"]
    lane, end = ep["slot"], ep["accepted_ticks"]
    exposures = [frame for frame in arm["exposures"] if frame["delivery_tick"] <= end]
    records = [frame["lanes"][lane] for frame in exposures]
    return dict(outcome=ep["outcome"], accepted_s=ep["accepted_s"], ascent_levels=support["ascent_levels"],
                descent_levels=support["descent_levels"], forbidden_contact=support["forbidden_contact"],
                sensor_frames=len(records), frames_with_changed_policy_pixels=sum(r["changed_processed_pixels"] > 0 for r in records),
                max_changed_policy_pixels=max(r["changed_processed_pixels"] for r in records),
                max_delivery_age_ticks=max(frame["delivery_tick"] - r["source_tick"]
                                           for frame, r in zip(exposures, records, strict=True)))


def run(args):
    from simulation.isaaclab.stair_verification import file_digest

    trials = trial_plan(args.directions, args.factors, args.repeats, args.seed)
    if not args.checkpoint or not args.checkpoint.is_file():
        raise ValueError("Provide an existing frozen checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    plan = dict(protocol="matched-stair-generalization-v1", seed=args.seed,
                checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=file_digest(args.checkpoint),
                model_dir=str(args.model_dir.resolve()), trials=trials, delay_native_exposures=DELAY_EXPOSURES,
                occlusion_native_rows=OCCLUSION_ROWS, occlusion_native_columns=OCCLUSION_COLUMNS,
                nominal_going_m=BASE_GOING, nominal_rise_m=BASE_RISE, heldout_rises_m=RISES,
                heldout_goings_m=GOINGS, gait_rule_id=GAIT_RULE_ID,
                terrain_friction=dict(control=[1., 1.], low_friction=[.60, .50], high_friction=[1.30, 1.15]),
                source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                source_sha256={name: file_digest(Path(__file__).with_name(name)) for name in
                               ("stair_generalization.py", "stair_course.py", "stair_env.py", "stair_vector_env.py",
                                "stair_vector_depth.py", "stair_vector_collect.py", "stair_policy.py")})
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    results = []
    for arm in ("control", "treatment"):
        with (args.output / f"{arm}.log").open("x") as log:
            subprocess.run([sys.executable, "-m", "simulation.isaaclab.stair_generalization", "--output",
                            str(args.output), "--arm", arm], stdout=log, stderr=subprocess.STDOUT, check=True)
        results.append(json.loads((args.output / f"{arm}.json").read_text()))
    control, treatment = results
    if any(r["checkpoint"]["sha256"] != plan["checkpoint_sha256"] or r["optimizer_updates"] for r in results):
        raise ValueError("Unmatched policies")
    np.testing.assert_allclose(control["initial_torso_pose"], treatment["initial_torso_pose"], rtol=0, atol=1e-5)
    pairs = []
    for row, original, changed in zip(trials, control["episodes"], treatment["episodes"], strict=True):
        if not (row["slot"] == original["slot"] == changed["slot"] and
                row["course"] == original["course"] == changed["course"]):
            raise ValueError("Unmatched episode identity")
        pairs.append(dict(id=row["id"], control=episode_summary(original, control),
                          treatment=episode_summary(changed, treatment)))
    summary = dict(protocol=plan["protocol"], checkpoint_sha256=plan["checkpoint_sha256"],
                   physics_dt_s=.002, pairs=pairs)
    (args.output / "paired.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("/workspace/stair-model"))
    parser.add_argument("--directions", choices=tuple(KINDS), nargs="+", default=tuple(KINDS))
    parser.add_argument("--factors", choices=FACTORS, nargs="+", default=FACTORS)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7301)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("control", "treatment"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.arm:
        execute_arm(args, json.loads((args.output / "plan.json").read_text()), args.arm == "treatment")
    else:
        run(args)


if __name__ == "__main__":
    main()
