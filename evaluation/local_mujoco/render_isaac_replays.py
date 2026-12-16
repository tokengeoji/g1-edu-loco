#!/usr/bin/env python3
"""Render the Isaac Lab body transforms into three synchronized views, offscreen.

The .mjb supplies G1 visual meshes and light only. No MuJoCo rollout, contact
computation, joint remapping or integration is used. Each link is placed at the
recorded PhysX world pose, which also avoids a different waist convention.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")
from render_compare_grid import (EPISODE_TITLES_KO, FFMPEG, FONTS, TERMINATION_KO,
                                 Image, ImageDraw, ImageFont, mujoco as mj, np, _sha256)
from isaac_comparison import EPISODES, MODELS
from simulation.mujoco.terrain_scene import course_boxes, route_surface

ROOT = Path(__file__).resolve().parent
FPS = 30
W, H = 1920, 540
CW, GAP, SCENE_Y, SCENE_H = 638, 3, 106, 382
NAVY, HEADER, LINE = "#101D29", "#192C3B", "#355062"
WHITE, GRAY, MINT, GOLD = "#F4FAFF", "#B9CCDB", "#69E5C6", "#FFC479"
CLOCK = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 17)
TERMINATIONS = dict(TERMINATION_KO, body_collision="몸체 충돌", deadline="시간 초과")


def read_record(folder, model, spec):
    """Read accepted camera-clock samples, including the actual terminal state."""
    eid = spec["episode_id"]
    base = folder / model / eid
    row = json.loads(base.with_suffix(".json").read_text())
    if row["model"] != model or any(row[k] != spec[k] for k in (
        "episode_id", "course", "step_height_cm", "step_depth_cm", "expected_steps",
        "terrain_friction", "depth_delay_exposures"
    )):
        raise ValueError(f"{base}: episode metadata mismatch")
    with np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
        t = data["t"].astype(float)
        names = data["body_names"].astype(str).tolist()
        pose = data["body_pose"].astype(float)
    if (t.ndim != 1 or not len(t) or abs(t[0]) > 1e-6 or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0) or abs(t[-1] - row["sim_time_s"]) > 1e-5
            or pose.shape != (len(t), len(names), 7) or len(set(names)) != len(names)
            or not np.isfinite(pose).all()
            or not np.allclose(np.linalg.norm(pose[:, :, 3:], axis=-1), 1., atol=2e-4)):
        raise ValueError(f"{base}: inconsistent times or link transforms")
    torso = pose[:, names.index("torso_link"), :3]
    if (abs(torso[0, 1]) > .1 or np.any(np.abs(torso) > 10)):
        raise ValueError(f"{base}: expected lane-local poses without a parked terminal")
    return dict(row=row, times=t, pose=pose, names=names)


def matrices(quaternions):
    q = np.asarray(quaternions, dtype=float)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    result = np.empty((len(q), 9))
    for quat, matrix in zip(q, result):
        mj.mju_quat2Mat(matrix, quat)
    return result.reshape(-1, 3, 3)


def add_box(scene, pos, half, rgb):
    g = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_BOX, np.asarray(half, dtype=float),
                    np.asarray(pos, dtype=float), np.eye(3).ravel(),
                    np.array((*rgb, 1.), dtype=np.float32))
    g.specular = .03
    scene.ngeom += 1


def prepare_scene(renderer, records, spec):
    """Build the training course once, and make a common, fixed observer view."""
    model, scene = renderer.model, renderer.scene
    kind = spec["course"]
    terrain = {"up": "stairs", "down": "stairs_down", "continuous": "stairs_up_down"}[kind]
    boxes, truth = course_boxes(terrain, step_height=spec["step_height_m"],
                                step_depth=spec["step_depth_m"], steps=spec["steps_per_flight"],
                                approach_m=spec["approach_m"])
    if kind == "up":
        # stair_course.Course bounds the approach of an ascent in the same way.
        boxes.insert(0, route_surface("iic_approach", -1., truth["start_x_m"], 0., -.02, truth["width_m"]))
    # Exclude collision proxies, decorative sites and the stock terrain.
    options = mj.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[1] = 1
    options.sitegroup[:] = 0
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth = {"up": 72., "down": 108., "continuous": 80.}[kind]
    cam.elevation = -19.
    height = spec["step_height_m"] * spec["steps_per_flight"]
    long = kind == "continuous"
    cam.distance = 6.75 if long else 4.85 + max(0., height - .68)
    cam.lookat[:] = [truth["landing_end_x_m"] / 2 - .13, 0., height * .46 + .55]
    data = mj.MjData(model)
    mj.mj_camlight(model, data)
    renderer.update_scene(data, camera=cam, scene_option=options)
    scene.flags[mj.mjtRndFlag.mjRND_FOG] = True
    for light in scene.lights[:scene.nlight]:
        if not light.headlight:
            light.pos[:] = [cam.lookat[0] - 1.45, -2., 5.]
    meshes = list(scene.geoms[:scene.ngeom])
    ids = np.array([g.objid for g in meshes])
    if any(g.objtype != mj.mjtObj.mjOBJ_GEOM or g.type != mj.mjtGeom.mjGEOM_MESH for g in meshes):
        raise ValueError("Expected G1 visual meshes")
    body_ids = model.geom_bodyid[ids]
    if set(body_ids) != set(range(1, model.nbody)):
        raise ValueError("Missing G1 body visuals")
    for record in records:
        record["indices"] = [record["names"].index(model.body(i).name) for i in body_ids]

    add_box(scene, [1.5, 5., -.12], [110., 110., .1], (.21, .274, .33))
    for i in range(-9, 16):
        add_box(scene, [i * .5, 2., -.0201], [.0025, 6., .001], (.263, .325, .374))
    for i in range(-7, 16):
        add_box(scene, [2., i * .5, -.0201], [7., .0025, .001], (.263, .325, .374))
    for b in boxes:
        name, xyz, size = b["name"], b["pos"], b["size"]
        is_step = "tread" in name
        color = (.63, .62, .56) if is_step else (.45, .55, .59)
        if name == "iic_landing":
            color = (.35, .57, .55)
        add_box(scene, xyz, size, color)
        if is_step:
            # Mark the exposed nosing inside the tread. This is visual only.
            side = 1 if kind == "down" or "down_tread" in name else -1
            x = xyz[0] + side * (size[0] - .0075)
            add_box(scene, [x, 0., xyz[2] + size[2]], [.0075, size[1], .0007], (.9, .59, .19))
    return meshes, model.geom_pos[ids], matrices(model.geom_quat[ids])


def render_pose(renderer, geometry, record, t):
    """Use the nearest recorded 30 Hz exposure on each 30 fps video tick."""
    times = record["times"]
    idx = int(np.searchsorted(times, t))
    if idx == len(times) or (idx and abs(t - times[idx-1]) < abs(times[idx] - t)):
        idx -= 1
    if idx != record.get("last"):
        meshes, local_p, local_R = geometry
        pose = record["pose"][idx, record["indices"]]
        rot = matrices(pose[:, 3:])
        positions = pose[:, :3] + np.einsum("nij,nj->ni", rot, local_p)
        rotations = rot @ local_R
        for g, pos, mat in zip(meshes, positions, rotations):
            g.pos[:] = pos
            g.mat[:] = mat
        record["image"] = Image.fromarray(renderer.render())
        record["last"] = idx
    return record["image"]


def template(records, spec):
    canvas = Image.new("RGB", (W, H), LINE)
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 0, W, 51), fill=NAVY)
    d.text((18, 25), "ISAAC SIM  5.1.0", font=FONTS[20, True], fill=MINT, anchor="lm")
    d.text((230, 25), EPISODE_TITLES_KO[spec["episode_id"]], font=FONTS[22, True], fill=WHITE, anchor="lm")
    d.text((W - 22, 25), "PhysX  500 Hz     /     정책  50 Hz     /     깊이  30 Hz",
           font=FONTS[16, True], fill=GRAY, anchor="rm")
    for i, record in enumerate(records):
        x = i * (CW + GAP)
        row = record["row"]
        accent = MINT if row["completion"] else GOLD
        reason = row["termination_reason"]
        status = "완주" if row["completion"] else "실패 · " + TERMINATIONS.get(reason, reason)
        d.rectangle((x, 52, x+CW-1, H-1), fill=HEADER)
        d.text((x + 17, 78), row["model"], font=FONTS[22, True], fill=WHITE, anchor="lm")
        d.text((x + CW - 17, 78), status, font=FONTS[18, True], fill=accent, anchor="rm")
        edge = row["edge_violation_rate"]
        edge = "—" if edge is None else f"{edge:.1%}"
        metrics = f"통과 {row['passed_steps']}/{row['expected_steps']}단    ·    모서리 침범률 (CoP) {edge}"
        d.text((x + 17, H-24), metrics, font=FONTS[16, True], fill=GRAY, anchor="lm")
        record["accent"] = accent
    return canvas


def encode(directory, spec, records, renderer):
    eid = spec["episode_id"]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{eid}.mp4"
    geometry = prepare_scene(renderer, records, spec)
    base = template(records, spec)
    end = max(r["times"][-1] for r in records)
    frames = math.ceil(end * FPS - 1e-5) + 1
    with TemporaryDirectory(dir=directory) as tmp:
        video, poster = Path(tmp) / target.name, Path(tmp) / f"{eid}.jpg"
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{W}x{H}",
               "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-threads", "6", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(video)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            try:
                for frame in range(frames):
                    t = frame / FPS
                    canvas = base.copy()
                    draw = ImageDraw.Draw(canvas)
                    for i, record in enumerate(records):
                        x = i * (CW + GAP)
                        canvas.paste(render_pose(renderer, geometry, record, t), (x, SCENE_Y))
                        elapsed = min(t, record["times"][-1])
                        done = elapsed >= record["times"][-1] - 1e-6
                        clock = f"{elapsed:05.2f} s"
                        color = record["accent"] if done else WHITE
                        if done:
                            draw.text((x+CW-112, H-24), "종료", font=FONTS[16, True], fill=color, anchor="rm")
                        draw.text((x+CW-17, H-24), clock, font=CLOCK, fill=color, anchor="rm")
                        y = SCENE_Y + SCENE_H
                        draw.rectangle((x, y, x+CW-1, y+2), fill=LINE)
                        if end and elapsed:
                            draw.rectangle((x, y, x+round((CW-1)*elapsed/end), y+2), fill=color)
                    if frame == frames // 2:
                        canvas.save(poster, quality=92, subsampling=0)
                    enc.stdin.write(canvas.tobytes())
            finally:
                enc.stdin.close()
            if enc.wait():
                raise RuntimeError(f"Failed to encode {target}")
        meta = dict(episode_id=eid, models=list(MODELS), frames=frames, fps=FPS,
                    width=W, height=H, final_s=end, source="PhysX body_link_pose_w",
                    replay_sha256={m: _sha256(directory.parent/m/f"{eid}.npz") for m in MODELS},
                    video_sha256=_sha256(video))
        info = Path(tmp) / f"{eid}.json"
        info.write_text(json.dumps(meta, indent=2) + "\n")
        video.replace(target)
        poster.replace(directory / poster.name)
        info.replace(directory / info.name)
    print(f"{target}  {frames} frames, {end:.3f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", choices=EPISODES, action="append", help="Render one selected case")
    parser.add_argument("--input", type=Path, default=ROOT / "results/isaac",
                        help="Root of model recordings. Outputs go into its videos/ directory.")
    args = parser.parse_args()
    specs = {s["episode_id"]: s for s in json.loads((ROOT / "eval_matrix.json").read_text())["episodes"]}
    # One common asset for all clips. All scene geometry except the G1 is replaced.
    asset = ROOT / "results" / "public_stair" / "episodes" / EPISODES[0] / "scene.mjb"
    model = mj.MjModel.from_binary_path(str(asset))
    model.vis.global_.fovy = 33.
    model.vis.quality.shadowsize = 4096
    model.vis.map.shadowclip = 1.45
    model.vis.headlight.ambient[:] = [.43, .46, .5]
    model.vis.headlight.diffuse[:] = [.27, .27, .27]
    model.vis.headlight.specular[:] = [.15, .15, .15]
    model.light_diffuse[:] = [.68, .66, .62]
    model.vis.rgba.fog[:3] = [.075, .12, .17]
    model.vis.map.fogstart = 1.65
    model.vis.map.fogend = 3.65
    with mj.Renderer(model, width=CW, height=SCENE_H) as renderer:
        for eid in args.episode or EPISODES:
            records = [read_record(args.input, m, specs[eid]) for m in MODELS]
            encode(args.input / "videos", specs[eid], records, renderer)


if __name__ == "__main__":
    main()
