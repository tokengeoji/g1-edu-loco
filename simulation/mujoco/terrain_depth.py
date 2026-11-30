#!/usr/bin/env python3
# Author: Codex (IIC)
"""Preview a G1 course or explicitly record a fixed head-camera measurement."""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from queue import Empty, SimpleQueue

import mujoco
import numpy as np
from PIL import Image

if __package__:
    from .terrain_scene import add_terrain, add_terrain_arguments, terrain_options
else:
    from terrain_scene import add_terrain, add_terrain_arguments, terrain_options

SIM_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM_DIR.parent / "src"))
from g1stairs.geometry import __main__ as stairs_cli
from g1stairs.geometry.projection import Calibration, camera_rays, deproject
from g1stairs.session import create_part, dump_line, read_jsonl, run_path, write_json


WIDTH, HEIGHT = 424, 240
CAMERA = "iic_head_depth"
FRAME = "sim_head_depth_optical"
SCALE_M = 0.001
MIN_M, MAX_M = 0.2, 5.0


def add_head_camera(spec, body="torso_link", pos=(0.095, 0, 0.39)):
    pitch = math.radians(28.0)
    spec.body(body).add_camera(name=CAMERA, pos=pos, fovy=62,
                               xyaxes=[0, -1, 0, math.sin(pitch), 0, math.cos(pitch)])
    spec.visual.global_.offwidth, spec.visual.global_.offheight = WIDTH, HEIGHT
    # Depth is deprojected through pixel centers. Use one sample per pixel on every GL backend.
    spec.visual.quality.offsamples = 0


def build_scene(model_path, terrain, options):
    spec = mujoco.MjSpec.from_file(str(model_path.resolve()))
    if spec.body("torso_link") is None or spec.modelname != "g1_29dof":
        raise ValueError("--model requires Unitree's floorless g1_29dof.xml")
    add_head_camera(spec)
    truth = add_terrain(spec, terrain, **options)
    spec.worldbody.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                             pos=[-1, -2, 4], dir=[0.4, 0.4, -1], diffuse=[0.8, 0.8, 0.8])
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, truth


def preview(model, data, truth):
    """Allow camera navigation while keeping the robot in its initial pose."""
    import mujoco.viewer

    keys = SimpleQueue()

    def on_key(key):
        if key in (ord("H"), ord("D"), ord("Q")):
            keys.put(key)

    print("장면 보기 · 창에서 H 전체/머리 시점 · D 머리 깊이 표시 · Q 종료", flush=True)
    with mujoco.viewer.launch_passive(model, data, key_callback=on_key,
                                      show_left_ui=False, show_right_ui=False) as view:
        with view.lock():
            view.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            view.cam.lookat[:] = [truth["end_x_m"] / 2, 0, max(0.55, truth["landing_z_m"] / 2)]
            view.cam.distance = max(3.8, truth["landing_end_x_m"] * 1.3, truth["landing_z_m"] * 2)
            view.cam.azimuth = 110
            view.cam.elevation = -18
        if truth["terrain"] == "stairs":
            course = (f'{truth["step_count"]} steps | rise {truth["riser_height_m"]:g} m'
                      f' | tread {truth["going_m"]:g} m')
        else:
            course = f'Ramp {truth["angle_deg"]:g} deg'
        view.set_texts((mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        f"Scene preview   {course}\nH head / orbit   D depth   Q close", ""))
        show_depth = False
        while view.is_running():
            try:
                key = keys.get_nowait()
            except Empty:
                key = None
            if key == ord("Q"):
                break
            if key == ord("H"):
                with view.lock():
                    # H is also a native MuJoCo shortcut for collision hulls.
                    view.opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = False
                    if view.cam.type == mujoco.mjtCamera.mjCAMERA_FIXED:
                        view.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                        print("시점 · 전체 장면", flush=True)
                    else:
                        view.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                        view.cam.fixedcamid = model.camera(CAMERA).id
                        print("시점 · 머리 카메라", flush=True)
            if key == ord("D"):
                # Keep static course geometry visible when D toggles the depth inset.
                with view.lock():
                    view.opt.flags[mujoco.mjtVisFlag.mjVIS_STATIC] = True
                show_depth = not show_depth
                if show_depth:
                    _, z16 = render_head_camera(model, data)
                    pixels = np.repeat(depth_preview(z16)[::2, ::2, None], 3, axis=2)
                    view.set_images((mujoco.MjrRect(8, 8, pixels.shape[1], pixels.shape[0]), pixels))
                    print("머리 깊이 · 표시", flush=True)
                else:
                    view.clear_images()
                    print("머리 깊이 · 숨김", flush=True)
            view.sync()
            time.sleep(1 / 30)


def capture(model, data, *, pose="static_qpos0"):
    cam = model.camera(CAMERA).id
    focal = HEIGHT / (2 * math.tan(math.radians(model.cam_fovy[cam]) / 2))
    intrinsics = {"width": WIDTH, "height": HEIGHT, "fx": focal, "fy": focal,
                  "cx": (WIDTH - 1) / 2, "cy": (HEIGHT - 1) / 2,
                  "distortion": "none", "coefficients": []}
    # OpenGL camera axes (+right,+up,-forward) to optical (+right,+down,+forward).
    rotation = data.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    calibration = {"source_frame": FRAME, "frame_id": "sim_world", "ground_z_m": 0.0,
                   "rotation": rotation.tolist(), "translation_m": data.cam_xpos[cam].tolist(),
                   "source": "mujoco_cam_xpos_xmat", "pose": pose}
    rgb, z16 = render_head_camera(model, data)
    return rgb, z16, intrinsics, calibration


def render_head_camera(model, data):
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        renderer.update_scene(data, camera=CAMERA)
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        depth_m = renderer.render()
    valid = np.isfinite(depth_m) & (depth_m >= MIN_M) & (depth_m <= MAX_M)
    z16 = np.zeros((HEIGHT, WIDTH), dtype=np.uint16)
    z16[valid] = np.rint(depth_m[valid] / SCALE_M).astype(np.uint16)
    return rgb, z16


def depth_preview(z16):
    # Brighter pixels are nearer. Black is reserved for missing depth.
    intensity = np.clip((MAX_M - z16 * SCALE_M) / (MAX_M - MIN_M), 0, 1)
    return np.where(z16 > 0, 1 + np.rint(intensity * 254), 0).astype(np.uint8)


def head_manifest(terrain, model_name, intrinsics):
    return {"source": "mujoco_head_camera", "model": model_name,
            "frame_id": FRAME, "clock_domain": "host_monotonic_ns",
            "encoding": "Z16", "dtype": "uint16", "depth_scale_m": SCALE_M,
            "invalid_depth_code": 0, "frame_count": 1, "frame_number_source": "recorder_sequence",
            "intrinsics": intrinsics, "valid_axial_range_m": [MIN_M, MAX_M],
            "mujoco_version": mujoco.__version__, "terrain": terrain}


def write_head_frame(out, rgb, z16, calibration, truth, simulation_time_s):
    (out / "frames").mkdir()
    frame_path = "frames/000000.npy"
    np.save(out / frame_path, z16, allow_pickle=False)
    with (out / "frames.jsonl").open("w", encoding="utf-8") as handle:
        dump_line(handle, {"frame_number": 0, "host_rx_monotonic_ns": time.monotonic_ns(),
                           "simulation_time_s": simulation_time_s, "file": frame_path})
    write_json(out / "calibration.json", calibration)
    write_json(out / "scene_truth.json", truth)
    Image.fromarray(rgb).save(out / "rgb.png")
    Image.fromarray(depth_preview(z16)).save(out / "depth_preview.png")


def record(args, rgb, z16, intrinsics, calibration, truth):
    metadata = head_manifest(args.terrain, "ideal_pinhole_on_g1_29dof", intrinsics)
    with create_part(args.runs_dir, args.run, "depth", metadata) as out:
        write_head_frame(out, rgb, z16, calibration, truth, simulation_time_s=0.)


def ramp_measurement(points):
    """Fit the central ascending profile using only the camera point cloud."""
    points = points.reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1) & (np.abs(points[:, 1]) < 0.25)
                    & (points[:, 0] > 0) & (points[:, 0] < MAX_M)]
    bin_m = 0.05
    bins = (points[:, 0] / bin_m).astype(int)
    profile = np.array([np.median(points[bins == i][:, (0, 2)], axis=0)
                        for i, count in zip(*np.unique(bins, return_counts=True)) if count >= 8])
    if len(profile) < 3:
        return None
    dx, dz = np.diff(profile, axis=0).T
    angles = np.rad2deg(np.arctan2(dz, dx))
    ascending = (dx < 1.7 * bin_m) & (angles > 3) & (angles < 35)
    edges = np.flatnonzero(np.diff(np.r_[False, ascending, False]))
    segments = [profile[i:j + 1] for i, j in edges.reshape(-1, 2)]
    if not segments:
        return None
    segment = max(segments, key=lambda group: np.ptp(group[:, 0]))
    x, z = segment.T
    if np.ptp(x) < 0.45:
        return None
    slope, intercept = np.polyfit(x, z, 1)
    return {"angle_deg": math.degrees(math.atan(slope)), "fit_bins": len(x),
            "visible_fit_span_m": float(np.ptp(x)),
            "profile_rmse_m": float(np.sqrt(np.mean((z - (slope * x + intercept)) ** 2)))}


def evaluate(args, z16, intrinsics, calibration, truth):
    run = run_path(args.runs_dir, args.run)
    if args.terrain == "ramp":
        points = deproject(z16, camera_rays(intrinsics), SCALE_M, Calibration.from_mapping(calibration))
        measured = ramp_measurement(points)
        error = None if measured is None else abs(measured["angle_deg"] - truth["angle_deg"])
        passed = error is not None and error <= 1 and measured["profile_rmse_m"] <= 0.01
        return {"terrain": "ramp", "expected_angle_deg": truth["angle_deg"], "observed": measured,
                "absolute_angle_error_deg": error, "tolerance_deg": 1, "max_profile_rmse_m": 0.01,
                "passed": passed}

    # Use exactly the repository's operator-facing recorded-depth measurement path.
    rc = stairs_cli.main(["measure", "--runs-dir", str(args.runs_dir), "--run", args.run])
    if rc:
        raise ValueError("g1 stairs measure failed")
    result = next(read_jsonl(run / "geometry" / "stairs.jsonl"))
    flights = [flight for flight in result["stair_flights"] if flight["direction"] == "ascending"]
    flight = max(flights, key=lambda f: f["riser_sample_count"], default=None)
    observed = None
    passed = False
    if flight is not None:
        observed = {key: flight[key] for key in ("riser_sample_count", "going_sample_count",
                                                "median_riser_height_m", "median_going_m")}
        rise = observed["median_riser_height_m"]
        going = observed["median_going_m"]
        passed = (observed["riser_sample_count"] >= 2 and observed["going_sample_count"] >= 1
                  and rise is not None and going is not None
                  and abs(rise - truth["riser_height_m"]) <= 0.02
                  and abs(going - truth["going_m"]) <= 0.03)
    return {"terrain": "stairs", "expected_rise_m": truth["riser_height_m"],
            "expected_going_m": truth["going_m"], "observed": observed, "rise_tolerance_m": 0.02,
            "going_tolerance_m": 0.03, "passed": passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path,
                        default=SIM_DIR / "vendor/unitree_mujoco/unitree_robots/g1/g1_29dof.xml",
                        help="Unitree g1_29dof.xml installed by simulation/setup.sh")
    parser.add_argument("--terrain", choices=["stairs", "ramp"], required=True)
    parser.add_argument("--runs-dir", type=Path, default=SIM_DIR / "runs")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true", help="open a stationary interactive scene (no recording)")
    mode.add_argument("--run", help="record and analyse a new measurement run")
    add_terrain_arguments(parser)
    args = parser.parse_args()
    try:
        model, data, truth = build_scene(args.model, args.terrain, terrain_options(args))
        if args.preview:
            preview(model, data, truth)
            return 0
        run = run_path(args.runs_dir, args.run)
        rgb, z16, intrinsics, calibration = capture(model, data)
        record(args, rgb, z16, intrinsics, calibration, truth)
        assessment = evaluate(args, z16, intrinsics, calibration, truth)
        write_json(run / "depth" / "comparison.json", assessment)
        print(json.dumps(assessment, ensure_ascii=False, allow_nan=False, indent=2))
        print(f"rgb.png, depth_preview.png, comparison.json: {run / 'depth'}")
        return 0 if assessment["passed"] else 1
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"terrain-depth: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
