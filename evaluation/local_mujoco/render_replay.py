#!/usr/bin/env python3
"""Generalized offline replay renderer (reusing PPO94 render_replay.py).

Replays recorded accepted qpos states from scene.mjb + replay.npz into MP4 without
re-running physics simulation.
"""
import argparse
import bisect
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MUJOCO_GL", "egl")

RENDER_LIB_CANDIDATES = [
    HERE / ".render-lib",
    Path(os.environ["G1_MUJOCO_RENDER_LIB"]) if os.environ.get("G1_MUJOCO_RENDER_LIB") else None,
    Path.home() / "g1-local-eval" / ".render-lib",
    Path.home() / "Downloads" / "g1-mujoco-ppo94" / ".render-lib",
]
for _candidate in RENDER_LIB_CANDIDATES:
    if _candidate is not None and _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
        break

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COURSE_LABELS = {
    "stairs": "상승",
    "stairs_down": "하강",
    "stairs_up_down": "상승→하강",
}
TERMINATIONS = {
    "complete": "완주",
    "fall": "낙상",
    "course_exit": "코스 이탈",
    "hardware_limit": "관절 한계 도달",
    "deadline": "제한 시간 종료",
    "runtime_error": "실행 오류",
    "hardware_limit_exceeded": "관절 한계 도달",
    "landing_reached": "도착면 진입",
    "landing_stabilized": "도착면 정지 완료",
    "time_limit": "제한 시간 종료",
    "incomplete_descent": "하강 지지 순서 미완료",
    "incomplete_ascent": "상승 지지 순서 미완료",
    "incomplete_upper_crossing": "상단 통과 미완료",
}

W, H = 1080, 608
TOP, SCENE_H, FPS = 66, 480, 25
FFMPEG = (
    shutil.which("ffmpeg")
    or str(Path.home() / "miniconda3/envs/g1-rpl-original-sim/bin/ffmpeg")
)
DARK = (19, 35, 43)
WHITE = (242, 247, 249)
SOFT = (177, 197, 203)
TEAL = (101, 217, 192)
AMBER = (255, 205, 118)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def _load_fonts():
    loaded = {}
    for size, bold in [(24, True), (19, False), (16, False), (15, False), (26, True)]:
        path = BOLD if bold else FONT
        if Path(path).is_file():
            loaded[(size, bold)] = ImageFont.truetype(path, size, index=1)
        else:
            loaded[(size, bold)] = ImageFont.load_default()
    return loaded


FONTS = _load_fonts()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def render(folder, *, force=False):
    folder = Path(folder)
    scene = folder / "scene.mjb"
    replay_path = folder / "replay.npz"
    result_path = folder / "result.json"
    if not (scene.is_file() and replay_path.is_file() and result_path.is_file()):
        raise FileNotFoundError(f"Missing scene.mjb, replay.npz, or result.json in {folder}")

    target = folder / "replay.mp4"
    video_meta_path = folder / "video.json"
    replay_sha = digest(replay_path)
    if not force and target.is_file() and video_meta_path.is_file():
        try:
            existing = json.loads(video_meta_path.read_text(encoding="utf-8"))
            if existing.get("replay_sha256") == replay_sha and target.stat().st_size > 0:
                print(f"{folder.name}: cached replay.mp4 up to date", flush=True)
                return target
        except Exception:
            pass

    report = json.loads(result_path.read_text(encoding="utf-8"))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    metrics = (
        json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        if (folder / "metrics.json").is_file()
        else None
    )
    course = report["course"]
    ep_spec = report.get("episode_spec") or manifest.get("episode_spec") or {}
    model_name = report.get("model_name") or manifest.get("model_name") or "policy"
    panel = ep_spec.get("panel", "")
    perturbation = ep_spec.get("perturbation", "")
    delay_exposures = int(manifest.get("depth_delay_exposures", 0))

    with np.load(replay_path, allow_pickle=False) as npz:
        qpos, times = npz["qpos"], npz["time"]
    if report.get("mujoco_version", mujoco.__version__) != mujoco.__version__:
        raise ValueError(
            f"MJB render version ({mujoco.__version__}) must match episode ({report.get('mujoco_version')})"
        )
    model = mujoco.MjModel.from_binary_path(str(scene))
    assert len(times) and qpos.shape == (len(times), model.nq)
    assert abs(times[0]) <= 1e-8 and np.all(np.diff(times) > 0)
    assert np.isfinite(qpos).all() and np.isfinite(times).all()
    if abs(times[-1] - report["sim_time_s"]) > 0.00051:
        raise ValueError("Replay end is not the last accepted simulation time")

    model.vis.global_.offwidth = max(model.vis.global_.offwidth, W)
    model.vis.global_.offheight = max(model.vis.global_.offheight, SCENE_H)
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = 106, -12, 2.95

    final = float(times[-1])
    grid = np.arange(math.ceil(final * FPS - 1e-8) + 1) / FPS
    chosen = [max(0, bisect.bisect_right(times, min(final, t) + 1e-9) - 1) for t in grid]
    assert chosen[0] == 0 and chosen[-1] == len(times) - 1

    depth = None
    if (folder / "depth_frames.npz").is_file():
        with np.load(folder / "depth_frames.npz", allow_pickle=False) as z:
            depth = z["exposure_s"], z["processed"]
        assert len(depth[0]) == len(depth[1])

    label = COURSE_LABELS.get(report["terrain"], report["terrain"])
    height = f"{100 * course['riser_height_m']:g} cm"
    step_count = int(course["step_count"])
    stairs = f"{step_count}단 상승 · {step_count}단 하강" if report["terrain"] == "stairs_up_down" else f"{step_count}단"
    geometry = f"{height}  /  {stairs}  /  디딤면 {100 * course['going_m']:g} cm"

    if metrics is not None:
        term_key = metrics["termination_reason"]
        terminal = TERMINATIONS.get(term_key, term_key)
        passed = metrics.get("passed_steps")
        expected = metrics.get("expected_steps")
        pass_txt = f"통과 {passed}/{expected}단" if passed is not None else "통과 NA"
    else:
        term_key = report["outcome"]
        terminal = TERMINATIONS.get(term_key, term_key)
        pass_txt = report["outcome"]

    pert_parts = []
    if perturbation and perturbation not in ("nominal", "center", "unseen_dim"):
        pert_parts.append(perturbation)
    summary = "  ·  ".join([p for p in [pass_txt, terminal, *pert_parts] if p])

    reject_file = folder / "rejected_step.json"
    violation = ""
    if reject_file.is_file():
        bad = json.loads(reject_file.read_text(encoding="utf-8")).get("violations", [])
        if bad:
            violation = bad[0]["joint"].replace("_joint", "")

    start_x = float(qpos[0, 0])
    temp = folder / "replay.writing.mp4"
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-video_size", f"{W}x{H}", "-framerate", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-threads", "3",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp),
    ]
    header_right = f"{model_name}  /  Panel {panel}  /  {folder.name}" if panel else f"{model_name}  /  {folder.name}"

    with mujoco.Renderer(model, height=SCENE_H, width=W) as renderer:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            try:
                for i, index in enumerate(chosen):
                    t = float(times[index])
                    data.qpos[:] = qpos[index]
                    data.time = t
                    mujoco.mj_forward(model, data)
                    torso = data.body("torso_link").xpos
                    cam.lookat[:] = [torso[0] + 0.32, 0.15 * torso[1], max(0.54, torso[2] - 0.15)]
                    renderer.update_scene(data, camera=cam)
                    viewport = Image.fromarray(renderer.render())
                    frame = Image.new("RGB", (W, H), DARK)
                    frame.paste(viewport, (0, TOP))
                    d = ImageDraw.Draw(frame)
                    accent = TEAL if term_key == "complete" else AMBER
                    d.rectangle((0, 0, 7, TOP - 1), fill=accent)
                    d.text((24, 13), label, font=FONTS[26, True], fill=WHITE)
                    d.text((int(d.textlength(label, font=FONTS[26, True])) + 48, 22), summary, font=FONTS[16, False], fill=SOFT)
                    d.text((W - 22, 19), header_right, anchor="rt", font=FONTS[16, False], fill=accent)
                    d.text((25, TOP + SCENE_H + 9), f"{t:05.2f} s   /   {final:05.2f} s", font=FONTS[24, True], fill=WHITE)
                    d.text((295, TOP + SCENE_H + 15), geometry, font=FONTS[16, False], fill=SOFT)
                    if i == len(chosen) - 1:
                        status = terminal + (f" · {violation}" if violation else "")
                    else:
                        status = f"골반 전진  {qpos[index, 0] - start_x:+.2f} m"
                    d.text((W - 24, TOP + SCENE_H + 17), status, anchor="rt", font=FONTS[16, False], fill=WHITE)
                    if depth is not None:
                        latest_di = bisect.bisect_right(depth[0], t + 1e-9) - 1
                        if latest_di >= 0:
                            di = max(0, latest_di - delay_exposures)
                            pixels = np.rint(255 * np.clip(depth[1][di], 0, 1)).astype("uint8")
                            resample = getattr(Image, "Resampling", Image).NEAREST
                            thumb = Image.fromarray(pixels).resize((144, 81), resample)
                            x, y = W - 170, TOP + 16
                            d.rounded_rectangle((x - 8, y - 6, x + 152, y + 106), radius=5, fill=DARK)
                            frame.paste(thumb, (x, y))
                            tag = f"정책 깊이(-{delay_exposures}f) · {depth[0][di]:.2f} s" if delay_exposures else f"정책 깊이 · {depth[0][di]:.2f} s"
                            d.text((x + 72, y + 84), tag, fill=WHITE, anchor="mt", font=FONTS[15, False])
                    encoder.stdin.write(frame.tobytes())
                    if i == len(chosen) // 2:
                        frame.save(folder / "preview.jpg", quality=89)
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Video encoder failed")

    temp.replace(target)
    metadata = dict(
        model=model_name,
        panel=panel,
        episode_id=folder.name,
        camera="Free tracking camera rendering accepted full qpos",
        frame_rate=FPS,
        source_frame_index=chosen,
        source_sim_time_s=times[chosen].tolist(),
        mujoco_version=mujoco.__version__,
        scene_sha256=digest(scene),
        replay_sha256=replay_sha,
        mp4_sha256=digest(target),
        terrain=report["terrain"],
        geometry=geometry,
        outcome=report["outcome"],
        termination_reason=term_key,
        summary=summary,
        violation=violation,
        depth_delay_exposures=delay_exposures,
        accepted_sim_time_s=final,
    )
    video_meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{folder.name}: rendered {len(chosen)} frames ({final:g}s) -> {target.name}", flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="+", type=Path, help="recorded episode directories containing scene.mjb and replay.npz")
    parser.add_argument("--force", action="store_true", help="re-render even if replay.mp4 matches current replay.npz")
    args = parser.parse_args()
    for folder in args.episodes:
        render(folder, force=args.force)


if __name__ == "__main__":
    main()
