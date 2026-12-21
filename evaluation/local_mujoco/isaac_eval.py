#!/usr/bin/env python3
"""G1 stair viewer and eight-case comparison. Run with ./run_isaac_live.sh."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parent
REPO = Path("/workspace/g1-edu-loco")
PUBLIC = Path("/workspace/stair-model")
DEVICE = "cuda:0"
sys.path.insert(0, str(ROOT))
from isaac_comparison import EPISODES, MODELS


def say(message):
    print(f"[G1] {message}", flush=True)


def options():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--course", choices=("up", "down", "continuous"))
    parser.add_argument("--height", type=int, help="계단 높이 (cm)")
    parser.add_argument("--going", type=int, help="디딤판 깊이 (cm)")
    parser.add_argument("--episode", choices=EPISODES, help="MuJoCo 비교 조건으로 한 환경 실행")
    parser.add_argument("--fixed", action="store_true", help="학습용 랜덤화 없이 표준 조건으로 실행")
    parser.add_argument("--batch", action="store_true", help="3모델 × 8환경 헤드리스 평가 및 CSV 저장")
    parser.add_argument("--depth", choices=("rtx", "raycast"), help="깊이 카메라 백엔드")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--headless", action="store_true", help="선택한 환경만 GUI 없이 1회 실행 (기본)")
    display.add_argument("--gui", action="store_true", help="RTX 호환 드라이버에서만 실시간 뷰어 사용")
    parser.add_argument("--once", action="store_true", help="GUI에서 한 번만 재생한 후 종료")
    parser.add_argument("--speed", type=float, default=1., help="GUI 재생 속도 상한 (기본 1배)")
    args = parser.parse_args()
    dims = (args.course, args.height, args.going)
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be positive")
    if (args.batch or args.episode) and any(x is not None for x in dims):
        parser.error("Use --course/--height/--going, --episode or --batch separately")
    if args.batch and (args.model or args.episode):
        parser.error("--batch evaluates all 3 models and 8 episodes")
    if not args.batch and not args.model:
        parser.error("Specify --model or --batch")
    if args.batch and args.gui:
        parser.error("--batch is always headless")
    args.headless = not args.gui
    args.depth = args.depth or ("raycast" if args.headless else "rtx")
    if not args.headless and args.depth == "raycast":
        parser.error("raycast requires --headless or --batch")
    args.fixed |= args.batch or bool(args.episode)
    args.once |= args.headless
    specs = {e["episode_id"]: e for e in json.loads((ROOT / "eval_matrix.json").read_text())["episodes"]}
    if args.batch:
        return args, [specs[eid] for eid in EPISODES]
    if args.episode:
        return args, [specs[args.episode]]
    course = args.course or "up"
    h = 17 if args.height is None else args.height
    g = 33 if args.going is None else args.going
    if min(h, g) <= 0:
        parser.error("Height and going must be positive")
    for eid in EPISODES:
        s = specs[eid]
        if (s["course"], s["step_height_cm"], s["step_depth_cm"]) == (course, h, g):
            return args, [s]
    s = dict(specs[EPISODES[0]], episode_id=f"live_{course}_{h}x{g}", course=course,
             step_height_cm=h, step_depth_cm=g, step_height_m=h / 100, step_depth_m=g / 100,
             expected_steps=8 if course == "continuous" else 4, seconds=24. if course == "continuous" else 12.)
    return args, [s]


def make_course(s, fixed):
    from simulation.isaaclab.stair_sequential import Course, EDGE_MARGIN_M, WEIGHTS

    c = Course(s["course"], s["step_height_m"], going_m=s["step_depth_m"], steps=s["steps_per_flight"],
               approach_m=s["approach_m"], speed_m_s=s["speed_m_s"], command_start_s=s["initial_stop_s"])
    c.gait_rule_id = "sequential-stairs"
    c.horizon_s = s["seconds"] if fixed else (18. if c.kind == "continuous" else 10.)
    c.terrain_static_friction = c.terrain_dynamic_friction = s["terrain_friction"]
    c.reward_weights = WEIGHTS.copy()
    # Extend dev-gpu0 FourStepCourse's 15 mm CoP margin to the two-flight course.
    c.tread_bounds = {
        b["name"]: (b["pos"][0] - b["size"][0] + EDGE_MARGIN_M,
                    b["pos"][0] + b["size"][0] - EDGE_MARGIN_M)
        for b in c.boxes if b["name"] in c.up_treads + c.down_treads
    }
    if (len(c.tread_bounds) != s["expected_steps"] or c.truth["width_m"] != s["width_m"]
            or any(s[k] for k in ("initial_y_m", "initial_yaw_deg", "initial_knee_offset_rad"))
            or s["depth_delay_exposures"] not in (0, 1) or s["landing_hold_s"] != 1.):
        raise ValueError(f"Unsupported initial condition or geometry in {s['episode_id']}")
    return c


def get_actor(model):
    import torch
    from simulation.policy.training_prep.stair_network import StairMeanPolicy
    from simulation.policy.prepare import FILES

    if model == "public_stair":
        net = StairMeanPolicy(PUBLIC)  # verifies hashes of the released ONNX initializers
        source = dict(sha256=FILES)
    else:
        checkpoint = ROOT / "checkpoints" / f"{model}.pt"
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        expected = json.loads((ROOT / "models" / model / "export.json").read_text())["sha256"]
        if digest != expected:
            raise ValueError(f"Unexpected checkpoint hash for {model}")
        data = torch.load(checkpoint, weights_only=True, map_location="cpu")
        update = data["metrics"]["update"]
        if update != 100:
            raise ValueError("Expected an update 100 checkpoint")
        net = StairMeanPolicy()
        net.load_state_dict(data["mean_policy"], strict=True)
        source = dict(sha256=digest, update=update)
    if not all(torch.isfinite(t).all() for t in net.parameters()):
        raise ValueError(f"Non-finite policy weights in {model}")
    return net.eval().to(DEVICE), source


def save_result(result, frames, robot):
    import numpy as np

    dest = ROOT / "results" / "isaac" / result["model"] / (result["episode_id"] + ".json")
    owner = ROOT.stat()
    ticks, root, q, pose = (np.asarray(column) for column in zip(*frames))
    if ticks[0] != 0 or ticks[-1] != result["rollout"]["accepted_ticks"] or not np.all(np.diff(ticks) > 0):
        raise RuntimeError("Incomplete recording")
    if not all(np.isfinite(x).all() for x in (root, q, pose)) or np.any(root[:, 0] < -5):
        raise RuntimeError("Unexpected replay pose")
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        if os.getuid() == 0:
            os.fchown(f.fileno(), owner.st_uid, owner.st_gid)
        np.savez_compressed(f, t=ticks / 500., root=root, q=q, body_pose=pose,
                            joint_names=np.asarray(robot.joint_names), body_names=np.asarray(robot.body_names))
    Path(f.name).replace(dest.with_suffix(".npz"))
    with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as f:
        if os.getuid() == 0:
            os.fchown(f.fileno(), owner.st_uid, owner.st_gid)
        json.dump(result, f, allow_nan=False, ensure_ascii=False, indent=2)
        f.write("\n")
    Path(f.name).replace(dest)


def check_materials(env):
    from pxr import UsdPhysics, UsdShade

    for index, course in enumerate(env.courses):
        for surface in course.surface_names:
            mesh = env.stage.GetPrimAtPath(f"/World/Course{index}/{surface}/geometry/mesh")
            material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial("physics")
            api = UsdPhysics.MaterialAPI(material.GetPrim())
            for val in (api.GetStaticFrictionAttr().Get(), api.GetDynamicFrictionAttr().Get()):
                if not math.isclose(val, course.terrain_static_friction, abs_tol=1e-6):
                    raise RuntimeError(f"Unexpected terrain friction on {surface}: {val}")


class WindowClosed(Exception):
    pass


class Viewer:
    """Render via the training stereo clock. Never advance PhysX from a GUI callback."""
    def __init__(self, env, app, speed):
        import carb.input
        import omni.appwindow
        from pxr import UsdLux, UsdGeom

        self.env, self.app, self.speed = env, app, speed
        self.paused = self.quit = False
        self.input = carb.input.acquire_input_interface()
        self.keyboard = omni.appwindow.get_default_app_window().get_keyboard()

        def handle(event, *_):
            if event.type == carb.input.KeyboardEventType.KEY_PRESS:
                if event.input == carb.input.KeyboardInput.P:
                    self.paused = not self.paused
                    self.last = time.perf_counter()
                if event.input == carb.input.KeyboardInput.Q:
                    self.quit = True
            return True

        self.subscription = self.input.subscribe_to_keyboard_events(self.keyboard, handle)
        dome = UsdLux.DomeLight.Define(env.stage, "/World/LocalSky")
        dome.CreateIntensityAttr(650.)
        sun = UsdLux.DistantLight.Define(env.stage, "/World/LocalSun")
        sun.CreateIntensityAttr(1800.)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set((35., -25., -30.))
        c = env.courses[0]
        x = c.truth["landing_end_x_m"] * .43
        y = float(env.lanes[0])
        z = float(env.lane_z[0]) + .5 + c.steps * c.rise_m / 2
        distance = 5.4 if c.kind == "continuous" else 4.0
        env.sim.set_camera_view(eye=(x - 1.15, y - distance, z + 1.35), target=(x, y, z))
        say("마우스로 시점 조절 · P 일시정지/재개 · Q 종료")

    def update_status(self, *, simulation_time_s, **_):
        if simulation_time_s == 0:
            self.last = time.perf_counter()
        if self.env.tick % 500 == 0:
            t = self.env.trackers[0]
            say(f"t={simulation_time_s:.1f}s  steps={t.level}/{len(t.route)}  hold={t.end_hold}/500")

    def prepare(self, _pose):
        while self.paused and not self.quit and self.app.is_running():
            self.env.sim.render()
            time.sleep(.02)
        if self.quit or not self.app.is_running():
            raise WindowClosed

    def capture(self):
        delay = self.last + 1 / (30 * self.speed) - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        self.last = time.perf_counter()

    def show_end(self):
        end = time.perf_counter() + 1.5
        while time.perf_counter() < end:
            self.prepare(None)
            self.env.sim.render()
            time.sleep(.02)

    def close(self):
        self.input.unsubscribe_to_keyboard_events(self.keyboard, self.subscription)


def run(app, args, specs, versions):
    import numpy as np
    import torch
    from simulation.isaaclab.stair_sequential_train import setup
    setup()
    if args.fixed:
        os.environ.update(G1_STAIR_DOMAIN_PROFILE="off", G1_STAIR_OBS_NOISE="clean")

    from simulation.isaaclab.stair_policy import load_config, PHYSICS_HZ, DEPTH_HZ, POLICY_TICKS
    from simulation.isaaclab.stair_smoke import USD, LAYERS, json_value
    from simulation.isaaclab.stair_sequential import SequentialTracker
    from simulation.isaaclab.stair_vector_collect import evaluate_vector_rollout
    from simulation.isaaclab.stair_vector_depth import VectorStairDepth, VectorStairInputs
    from simulation.isaaclab.stair_vector_env import StairVectorEnv

    if (PHYSICS_HZ, DEPTH_HZ, POLICY_TICKS) != (500, 30, 10):
        raise RuntimeError("Unexpected training clocks")
    for name, expected in LAYERS.items():
        if hashlib.sha256((USD.parent / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Unexpected USD layer: {name}")
    torch.set_num_threads(1)
    torch.manual_seed(specs[0]["seed"])
    delays = np.array([s["depth_delay_exposures"] for s in specs])
    delayed = torch.as_tensor(delays.astype(bool), device=DEVICE)[:, None, None]
    has_delay = bool(delays.any())

    class Inputs(VectorStairInputs):
        def capture(self, axial, tick):
            if args.batch:
                env.record(np.flatnonzero(env.active))
            output = super().capture(axial, tick)
            if has_delay and self.previous_exposure is not None:
                previous = self.previous_exposure
                self.delivered = (np.where(delays, previous[0], self.frame_id),
                                  np.where(delays, previous[1], tick),
                                  torch.where(delayed, previous[2], self.latest[2]))
            return output

        def observe(self, tick, **signals):
            result = super().observe(tick, **signals)
            expected = np.maximum(0, tick * DEPTH_HZ // PHYSICS_HZ - delays)
            if not np.all(self.depth_frame_ids[-1] == expected):
                raise RuntimeError(f"Unexpected stereo exposure at tick {tick}")
            return result

    class LocalEnv(StairVectorEnv):
        def _read_state(self):
            state = super()._read_state()
            if args.batch:
                self.previous_poses = getattr(self, "poses", None)
                self.poses = self.robot.data.body_link_pose_w.clone()
            return state

        def record(self, slots):
            root = self.state["root"][:, :7].cpu().numpy().copy()
            root[:, 1] -= self.lanes
            q = self.state["q"].cpu().numpy()
            poses = self.poses.cpu().numpy().copy()
            for i in slots:
                tick = int(self.accepted_ticks[i])
                if self.frames[i] and tick == self.frames[i][-1][0]:
                    continue
                if tick < self.tick:  # rejected final candidate
                    poses[i] = self.previous_poses[i].cpu().numpy()
                poses[i, :, 1] -= self.lanes[i]
                poses[i, :, 2] -= self.lane_z[i]
                self.frames[i].append((tick, root[i], q[i].copy(), poses[i]))

        def _targets(self, raw_action):
            targets = super()._targets(raw_action)
            # The sequential trainer samples a motor delay even with its domain profile off.
            if args.fixed:
                self.delay_ticks.zero_()
            return targets

        def _park(self, ids):
            if args.batch:
                self.record(ids.tolist())
            if args.headless:
                super()._park(ids)  # in a one-lane GUI, keep the terminal pose visible

        def advance(self, raw_action, *, after_substep=None, trace=None):
            def on_tick(world):
                for i, tracker in enumerate(world.trackers):
                    self.peak_hold[i] = max(self.peak_hold[i], tracker.end_hold)
                if args.headless and world.tick % 1000 == 0:
                    say(f"t={world.tick / PHYSICS_HZ:.1f}s  active={int(world.active.sum())}/{world.count}")
                if after_substep is not None:
                    after_substep(world)
            return super().advance(raw_action, after_substep=on_tick, trace=trace)

    courses = [make_course(s, args.fixed) for s in specs]
    profile = "fixed-mujoco" if args.fixed else "sequential-training"
    if args.depth == "raycast":
        profile += "-stereo-raycast"
    say(f"{torch.cuda.get_device_name(0)} · {profile} · {len(courses)} env")
    policy = Inputs(PUBLIC, len(specs), DEVICE)
    models = MODELS if args.batch else (args.model,)
    actors = {model: get_actor(model) for model in models}
    def camera_factory(cfg, n, dev):
        if args.depth == "rtx":
            return VectorStairDepth(n, cfg, dev)
        from isaac_stereo import RaycastStereo
        return RaycastStereo(n, cfg, dev, courses)

    env = LocalEnv(courses, load_config(PUBLIC), USD, DEVICE, tracker_factory=SequentialTracker,
                   camera_factory=camera_factory)
    if args.depth == "raycast":
        env.camera.env = env
    env.joints.verify_axes(env.robot, env.sim, env.stage, env.robot_prim_path)
    if not env.sequential or len(env.joints.names) != 29 or not math.isclose(env.sim.get_physics_dt(), .002, rel_tol=1e-6):
        raise RuntimeError("Unexpected PhysX/URDF contract")
    if args.fixed:
        check_materials(env)
    say("Verified 29 axes · URDF guards · 500 Hz PhysX · 50 Hz policy · 30 Hz stereo")
    viewer = None if args.headless else Viewer(env, app, args.speed)
    count = 0
    replay = 0
    try:
        while True:
            for model, (actor, source) in actors.items():
                start = time.perf_counter()
                env.frames = [[] for _ in specs]
                env.peak_hold = [0] * len(specs)
                seed = specs[0]["seed"] + (0 if args.fixed else replay)
                env.evaluation_identity = None if args.fixed else (seed, 0)
                torch.manual_seed(seed)
                say(f"{model} · {specs[0]['episode_id'] if not args.batch else '8 cases'} · run {replay+1}")
                with torch.no_grad():
                    rows, meta = evaluate_vector_rollout(env, courses, actor, policy, viewer=viewer)
                for i, (s, row) in enumerate(zip(specs, rows, strict=True)):
                    support = row["support"]
                    k, n = support["edge_feet"], support["support_feet"]
                    reason = row["outcome"]
                    passed = int(support["max_step_reached"])
                    say(f"{model}  {s['episode_id']}  {reason}  {passed}/{s['expected_steps']} steps  "
                        f"{row['accepted_s']:.3f}s  hold={env.peak_hold[i]}/500  CoP={k}/{n}")
                    if args.batch:
                        result = dict(s, model=model, completion=int(row["success"]), passed_steps=passed,
                                      sim_time_s=row["accepted_s"], raw_outcome=reason,
                                      termination_reason="hardware_limit" if reason == "hardware_limit_exceeded" else reason,
                                      strict_hold_ticks=env.peak_hold[i], edge_count=k, support_count=n,
                                      edge_violation_rate=k/n if n else None, engine_profile=profile, **versions,
                                      source=source, clocks_hz=[PHYSICS_HZ, PHYSICS_HZ//POLICY_TICKS, DEPTH_HZ],
                                      batch_seed=seed, gpu=torch.cuda.get_device_name(0),
                                      rollout=row, scene=meta, collider_geometry=courses[i].collider_geometry,
                                      material_checked=True, depth_delivery_checked=True, motor_delay_ticks=0)
                        save_result(json_value(result), env.frames[i], env.robot)
                    count += 1
                wall = time.perf_counter() - start
                say(f"{model} · {meta['depth_exposures']} stereo frames · {wall:.1f}s wall")
                if viewer is not None:
                    viewer.show_end()
            if args.once:
                break
            replay += 1
    finally:
        if viewer is not None:
            viewer.close()
    say(f"finished {count}/{len(specs)*len(models)}")


def main():
    args, specs = options()
    sys.argv = sys.argv[:1]
    # The MuJoCo checkout has a regular "simulation" package. The training
    # checkout uses namespace packages, so even a later local path shadows it.
    sys.path[:] = [str(REPO)] + [p for p in sys.path if Path(p).resolve() != ROOT]
    if args.depth == "raycast":
        import importlib.util
        module = importlib.util.spec_from_file_location("isaac_stereo", ROOT / "isaac_stereo.py")
        stereo = sys.modules["isaac_stereo"] = importlib.util.module_from_spec(module)
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD", "--", "simulation"], check=True)
    versions = dict(commit=commit, isaac_sim=Path("/isaac-sim/VERSION").read_text().strip(),
                    isaac_lab=Path("/workspace/isaaclab/VERSION").read_text().strip())
    if not versions["isaac_sim"].startswith("5.1.0") or versions["isaac_lab"] != "2.3.0":
        raise RuntimeError(f"Unexpected Isaac runtime {versions}")
    say(f"Isaac Sim {versions['isaac_sim']} · Isaac Lab {versions['isaac_lab']} · {commit[:12]}")
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=args.headless, enable_cameras=args.depth == "rtx", device=DEVICE)
    try:
        if args.depth == "raycast":
            module.loader.exec_module(stereo)
        run(launcher.app, args, specs, versions)
    except WindowClosed:
        say("closed")
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        launcher.app.close(skip_cleanup=args.headless)


if __name__ == "__main__":
    main()
