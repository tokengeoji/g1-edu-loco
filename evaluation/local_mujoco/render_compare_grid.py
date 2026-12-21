#!/usr/bin/env python3
"""Run 8 representative environments across 3 models, render 3-way side-by-side MP4s,
and generate a static interactive HTML gallery (results/compare_gallery.html).

Usage:
  python3 render_compare_grid.py
  python3 render_compare_grid.py --models public_stair=./models/public_stair gpu0_u100=./models/gpu0_u100 gpu1_u100=./models/gpu1_u100
"""
import argparse
import bisect
import hashlib
import html
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MUJOCO_GL", "egl")

# Ensure we run with Python 3.10 + .render-lib when rendering EGL frames on host.
HOST_PY310 = Path("/usr/bin/python3")
if os.environ.get("G1_GRID_REEXEC") != "1" and sys.version_info[:2] != (3, 10) and HOST_PY310.is_file():
    env = os.environ.copy()
    env["G1_GRID_REEXEC"] = "1"
    os.execve(str(HOST_PY310), [str(HOST_PY310), str(Path(__file__).resolve()), *sys.argv[1:]], env)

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

DEFAULT_MATRIX = HERE / "eval_matrix.json"
DEFAULT_OUTPUT = HERE / "results"
DEFAULT_MODELS = [
    ("public_stair", HERE / "models/public_stair"),
    ("gpu0_u100", HERE / "models/gpu0_u100"),
    ("gpu1_u100", HERE / "models/gpu1_u100"),
]
DEFAULT_EPISODES = [
    "A_up_17x33_center",
    "A_down_17x33_center",
    "B_up_14x30",
    "B_up_19x29",
    "B_up_24x28",
    "B_cont_14x30",
    "C2_down_17x33_low_friction",
    "C2_up_17x33_depth_delay_1f",
]

EPISODE_TITLES_KO = {
    "A_up_17x33_center": "패널 A · 17×33 cm 상행 (중앙)",
    "A_down_17x33_center": "패널 A · 17×33 cm 하행 (중앙)",
    "B_up_14x30": "패널 B · 14×30 cm 상행",
    "B_up_19x29": "패널 B · 19×29 cm 상행",
    "B_up_24x28": "패널 B · 24×28 cm 상행",
    "B_cont_14x30": "패널 B · 14×30 cm 연속 4+4단 (8단)",
    "C2_down_17x33_low_friction": "패널 C-2 · 17×33 cm 저마찰 0.5 하행",
    "C2_up_17x33_depth_delay_1f": "패널 C-2 · 17×33 cm 30 Hz 깊이 1프레임 지연 상행",
}

TERMINATION_KO = {
    "complete": "완주",
    "fall": "낙상",
    "course_exit": "코스 이탈",
    "hardware_limit": "관절 한계 도달",
    "deadline": "시간 초과/미완료",
    "runtime_error": "실행 오류",
}

COURSE_KO = {"up": "상행", "down": "하행", "continuous": "연속 4+4단"}

FFMPEG = (
    shutil.which("ffmpeg")
    or str(Path.home() / "miniconda3/envs/g1-rpl-original-sim/bin/ffmpeg")
)

# 3-way side-by-side canvas layout: 1920 x 640
COL_W = 638
DIV_W = 3
TOP_BAR_H = 54
SUB_BAR_H = 74
SCENE_H = 444
BOT_BAR_H = 68
FPS = 25

BG = (14, 24, 30)
BAR_BG = (20, 34, 42)
SUB_BG = (25, 42, 52)
DIV_COLOR = (54, 78, 90)
WHITE = (242, 247, 250)
MUTED = (165, 188, 198)
TEAL = (88, 224, 192)
AMBER = (255, 196, 102)
CORAL = (248, 118, 118)

FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def _load_fonts():
    loaded = {}
    for size, bold in [(22, True), (20, True), (18, True), (16, True), (16, False), (15, False), (14, False), (13, False)]:
        path = FONT_BOLD if bold else FONT_REG
        if Path(path).is_file():
            loaded[(size, bold)] = ImageFont.truetype(path, size, index=1)
        else:
            loaded[(size, bold)] = ImageFont.load_default()
    return loaded


FONTS = _load_fonts()


def _parse_models(raw_specs):
    if not raw_specs:
        return list(DEFAULT_MODELS)
    parsed = []
    for spec in raw_specs:
        if "=" not in spec:
            raise ValueError(f"Expected NAME=PATH, got {spec!r}")
        name, path_str = spec.split("=", 1)
        parsed.append((name.strip(), Path(path_str).expanduser().resolve()))
    return parsed


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_metric(val, fmt="{:.4f}"):
    if val is None:
        return "NA"
    return fmt.format(val)


def _fmt_edge_pct(val):
    if val is None:
        return "NA"
    return f"{100.0 * float(val):.1f}%"


def _load_column_source(model_name, ep_dir):
    """Load recorded scene.mjb, replay.npz, depth_frames.npz, metrics.json for one model column."""
    ep_dir = Path(ep_dir)
    metrics_path = ep_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else None
    scene_path = ep_dir / "scene.mjb"
    replay_path = ep_dir / "replay.npz"
    manifest_path = ep_dir / "manifest.json"

    if not (scene_path.is_file() and replay_path.is_file() and metrics is not None):
        raise FileNotFoundError(f"Missing scene, replay, or metrics in {ep_dir}")
    if metrics.get("termination_reason") == "runtime_error":
        raise RuntimeError(f"{ep_dir}: {metrics.get('error_message', 'runtime_error')}")

    with np.load(replay_path, allow_pickle=False) as npz:
        qpos = npz["qpos"].copy()
        times = npz["time"].copy()
    model = mujoco.MjModel.from_binary_path(str(scene_path))
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, COL_W)
    model.vis.global_.offheight = max(model.vis.global_.offheight, SCENE_H)
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    # View the step risers from below the flight so the near edge does not hide the feet.
    cam.azimuth = 110.0 if metrics["course"] == "down" else 70.0
    cam.elevation, cam.distance = -18.0, 2.68
    course = json.loads((ep_dir / "result.json").read_text())["course"]

    depth = None
    if (ep_dir / "depth_frames.npz").is_file():
        with np.load(ep_dir / "depth_frames.npz", allow_pickle=False) as z:
            depth = (z["exposure_s"].copy(), z["processed"].copy())
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    delay_exposures = int(manifest.get("depth_delay_exposures", 0))

    reject_joint = ""
    reject_file = ep_dir / "rejected_step.json"
    if reject_file.is_file():
        bad = json.loads(reject_file.read_text(encoding="utf-8")).get("violations", [])
        if bad:
            reject_joint = bad[0]["joint"].replace("_joint", "")

    return {
        "model": model_name,
        "episode_spec": manifest.get("episode_spec"),
        "metrics": metrics,
        "mj_model": model,
        "mj_data": data,
        "cam": cam,
        "course": course,
        "qpos": qpos,
        "times": times,
        "start_x": float(qpos[0, 0]),
        "final_s": float(times[-1]),
        "depth": depth,
        "delay_exposures": delay_exposures,
        "reject_joint": reject_joint,
        "replay_sha256": _sha256(replay_path),
    }


def render_grid_video(ep_spec, model_names, output_dir, grid_dir, *, force=False):
    ep_id = ep_spec["episode_id"]
    grid_dir.mkdir(parents=True, exist_ok=True)
    target = grid_dir / f"{ep_id}_compare.mp4"
    poster = grid_dir / f"{ep_id}_poster.jpg"
    meta_path = grid_dir / f"{ep_id}_compare.json"

    sources = [_load_column_source(name, output_dir / name / "episodes" / ep_id) for name in model_names]
    for source in sources:
        if source["episode_spec"] != ep_spec or source["metrics"]["model"] != source["model"]:
            raise ValueError(f"{source['model']}/{ep_id}: mismatched recording, rerun with --force-sim")
    sig = {s["model"]: s["replay_sha256"] for s in sources}
    overlay = {"episode": ep_spec, "metrics": [s["metrics"] for s in sources],
               "joints": [s["reject_joint"] for s in sources], "version": 3}
    overlay_sha = hashlib.sha256(json.dumps(overlay, sort_keys=True).encode()).hexdigest()
    if not force and target.is_file() and meta_path.is_file():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if (old.get("replay_signatures") == sig and old.get("models") == list(model_names)
                    and old.get("overlay_sha256") == overlay_sha and poster.is_file()
                    and old.get("mp4_sha256") == _sha256(target)):
                print(f"  [cached] {target.name}", flush=True)
                return target, poster, sources
        except Exception:
            pass

    n_cols = len(sources)
    total_w = n_cols * COL_W + (n_cols - 1) * DIV_W
    # H.264 yuv420p requires even width and height.
    if total_w % 2 != 0:
        total_w += 1
    total_h = TOP_BAR_H + SUB_BAR_H + SCENE_H + BOT_BAR_H
    if total_h % 2 != 0:
        total_h += 1

    max_final_s = max(s["final_s"] for s in sources)
    if max_final_s <= 0.0:
        grid_t = np.array([0.0])
    else:
        grid_t = np.arange(math.ceil(max_final_s * FPS - 1e-8) + 1) / FPS

    env_title = EPISODE_TITLES_KO.get(
        ep_id,
        f"패널 {ep_spec['panel']} · {ep_spec['step_height_cm']}×{ep_spec['step_depth_cm']} cm "
        f"{COURSE_KO.get(ep_spec['course'], ep_spec['course'])} ({ep_spec['perturbation']})",
    )
    env_sub = (
        f"{ep_id}  |  단높이 {ep_spec['step_height_cm']} cm · 디딤면 {ep_spec['step_depth_cm']} cm · "
        f"{ep_spec['expected_steps']}단  |  마찰 {ep_spec['terrain_friction']:g}  |  "
        f"30 Hz 깊이 지연 {ep_spec['depth_delay_exposures']}프레임"
    )

    renderers = []
    temp = grid_dir / f"{ep_id}_compare.writing.mp4"
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-video_size", f"{total_w}x{total_h}", "-framerate", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-threads", "4",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp),
    ]
    resample = getattr(Image, "Resampling", Image).NEAREST

    try:
        for s in sources:
            renderers.append(mujoco.Renderer(s["mj_model"], height=SCENE_H, width=COL_W))

        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            try:
                for fi, t_now in enumerate(grid_t):
                    canvas = Image.new("RGB", (total_w, total_h), BG)
                    draw = ImageDraw.Draw(canvas)

                    # Global top environment header
                    draw.rectangle((0, 0, total_w, TOP_BAR_H - 1), fill=BAR_BG)
                    draw.rectangle((0, 0, 8, TOP_BAR_H - 1), fill=TEAL)
                    draw.text((22, 12), env_title, font=FONTS[22, True], fill=WHITE)
                    draw.text(
                        (total_w - 22, 16),
                        f"{min(t_now, max_final_s):05.2f} s / {max_final_s:05.2f} s   |   MuJoCo 3.2.3 · 500 Hz",
                        anchor="rt",
                        font=FONTS[16, True],
                        fill=TEAL,
                    )

                    # Footer bar
                    foot_y = TOP_BAR_H + SUB_BAR_H + SCENE_H
                    draw.rectangle((0, foot_y, total_w, total_h), fill=BAR_BG)
                    draw.text((22, foot_y + 22), env_sub, font=FONTS[15, False], fill=MUTED)
                    draw.text(
                        (total_w - 22, foot_y + 22),
                        "동일 조건 · 시뮬레이션 시간 기준 동기 재생  |  먼저 종료된 모델은 마지막 자세 유지",
                        anchor="rt",
                        font=FONTS[14, False],
                        fill=MUTED,
                    )

                    # Render each model column
                    for ci, (s, rend) in enumerate(zip(sources, renderers)):
                        x0 = ci * (COL_W + DIV_W)
                        if ci > 0:
                            draw.rectangle((x0 - DIV_W, TOP_BAR_H, x0 - 1, foot_y - 1), fill=DIV_COLOR)

                        m = s.get("metrics") or {}
                        comp = int(m.get("completion", 0))
                        term_key = m.get("termination_reason", "runtime_error")
                        term_ko = TERMINATION_KO.get(term_key, term_key)
                        status_label = "완주" if comp == 1 else f"실패 ({term_ko})"
                        accent = TEAL if comp == 1 else (CORAL if term_key in ("fall", "runtime_error") else AMBER)
                        passed = m.get("passed_steps")
                        exp_n = m.get("expected_steps", ep_spec["expected_steps"])
                        pass_txt = f"{passed}/{exp_n}단" if passed is not None else "NA"
                        edge_txt = _fmt_edge_pct(m.get("edge_violation_rate"))
                        slide_txt = _fmt_metric(m.get("mean_feet_slide"), "{:.3f}")

                        # Per-column model + metrics overlay bar
                        draw.rectangle((x0, TOP_BAR_H, x0 + COL_W - 1, TOP_BAR_H + SUB_BAR_H - 1), fill=SUB_BG)
                        draw.rectangle((x0, TOP_BAR_H, x0 + COL_W - 1, TOP_BAR_H + 3), fill=accent)
                        draw.text((x0 + 14, TOP_BAR_H + 7), s["model"], font=FONTS[20, True], fill=WHITE)
                        draw.text(
                            (x0 + COL_W - 14, TOP_BAR_H + 12),
                            status_label,
                            anchor="rt",
                            font=FONTS[16, True],
                            fill=accent,
                        )
                        draw.text(
                            (x0 + 14, TOP_BAR_H + 40),
                            f"통과 {pass_txt}   ·   edge_violation_rate {edge_txt}   ·   미끄러짐 {slide_txt} m/s",
                            font=FONTS[16, False],
                            fill=MUTED,
                        )

                        scene_y = TOP_BAR_H + SUB_BAR_H
                        if "final_image" in s:
                            canvas.paste(s["final_image"], (x0, scene_y))
                            continue
                        times = s["times"]
                        qpos = s["qpos"]
                        t_clamped = min(float(t_now), s["final_s"])
                        idx = max(0, bisect.bisect_right(times, t_clamped + 1e-9) - 1)
                        t_col = float(times[idx])
                        mj_m, mj_d, cam = s["mj_model"], s["mj_data"], s["cam"]
                        mj_d.qpos[:] = qpos[idx]
                        mj_d.time = t_col
                        mujoco.mj_forward(mj_m, mj_d)
                        torso = mj_d.body("torso_link").xpos
                        cam.lookat[:] = [torso[0] + 0.27, 0.5 * torso[1], max(0.54, torso[2] - 0.16)]
                        if ep_spec["course"] == "continuous":
                            course = s["course"]
                            u = min(1., max(0., (torso[0] - course["upper_start_x_m"]) / course["upper_platform_m"]))
                            cam.azimuth = 70 + 40 * u**2 * (3 - 2*u)
                        rend.update_scene(mj_d, camera=cam)
                        vp = Image.fromarray(rend.render())
                        canvas.paste(vp, (x0, scene_y))

                        # Depth inset in top-right of each viewport
                        if s["depth"] is not None:
                            d_exp, d_proc = s["depth"]
                            latest_di = bisect.bisect_right(d_exp, t_col + 1e-9) - 1
                            if latest_di >= 0:
                                di = max(0, latest_di - s["delay_exposures"])
                                pix = np.rint(255 * np.clip(d_proc[di], 0, 1)).astype("uint8")
                                thumb = Image.fromarray(pix).resize((112, 63), resample)
                                tx, ty = x0 + COL_W - 124, scene_y + 10
                                draw.rounded_rectangle((tx - 5, ty - 4, tx + 117, ty + 81), radius=4, fill=BAR_BG)
                                canvas.paste(thumb, (tx, ty))
                                dtag = f"깊이 {d_exp[di]:.2f}s" + (f" (-{s['delay_exposures']}f)" if s["delay_exposures"] else "")
                                draw.text((tx + 56, ty + 65), dtag, anchor="mt", font=FONTS[13, False], fill=WHITE)

                        # Bottom-left live per-column sim clock & progress badge
                        prog = float(qpos[idx, 0] - s["start_x"])
                        finished = (t_now >= s["final_s"] - 1e-6)
                        badge_txt = f"{t_col:05.2f}s  |  진행 {prog:+.2f}m"
                        if finished:
                            extra = f" · {s['reject_joint']}" if s["reject_joint"] else ""
                            badge_txt = f"종료 {t_col:05.2f}s · {term_ko}{extra}"
                        bx0, by0 = x0 + 10, scene_y + SCENE_H - 36
                        bx1 = min(x0 + COL_W - 10, bx0 + int(draw.textlength(badge_txt, font=FONTS[14, False])) + 20)
                        draw.rounded_rectangle((bx0, by0, bx1, by0 + 28), radius=4, fill=BAR_BG)
                        draw.text((bx0 + 10, by0 + 5), badge_txt, font=FONTS[14, False], fill=accent if finished else WHITE)

                        if finished:
                            s["final_image"] = canvas.crop((x0, scene_y, x0 + COL_W, foot_y))

                    enc.stdin.write(canvas.tobytes())
                    if fi == len(grid_t) // 2:
                        canvas.save(poster, quality=88)
            finally:
                enc.stdin.close()
            if enc.wait():
                raise RuntimeError(f"ffmpeg failed while encoding {target}")
    finally:
        for rend in renderers:
            if rend is not None:
                rend.close()

    temp.replace(target)
    meta = {
        "episode_id": ep_id,
        "panel": ep_spec["panel"],
        "models": list(model_names),
        "frames": int(len(grid_t)),
        "fps": FPS,
        "duration_s": float(max_final_s),
        "replay_signatures": sig,
        "overlay_sha256": overlay_sha,
        "mp4_sha256": _sha256(target),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  [rendered] {target.name} ({len(grid_t)} frames, {max_final_s:.2f}s)", flush=True)
    return target, poster, sources


def build_gallery_html(gallery_path, episode_specs, model_names, items):
    """Build a self-contained static HTML gallery for instant side-by-side playback."""
    payload = []
    for ep, mp4_rel, poster_rel, sources in items:
        rows = []
        n_comp = 0
        for s in sources:
            m = s.get("metrics") or {}
            comp = int(m.get("completion", 0))
            n_comp += comp
            term_key = m.get("termination_reason", "runtime_error")
            rows.append({
                "model": s["model"],
                "completion": comp,
                "termination_reason": term_key,
                "termination_ko": TERMINATION_KO.get(term_key, term_key),
                "pass_rate": _fmt_metric(m.get("pass_rate"), "{:.4f}"),
                "passed_steps": f"{m['passed_steps']}/{m['expected_steps']}" if m.get("passed_steps") is not None else "NA",
                "edge_violation_rate": _fmt_edge_pct(m.get("edge_violation_rate")),
                "mean_feet_slide": _fmt_metric(m.get("mean_feet_slide"), "{:.4f}"),
                "mean_action_rate": _fmt_metric(m.get("mean_action_rate"), "{:.4f}"),
                "peak_torque_ratio": _fmt_metric(m.get("peak_torque_ratio"), "{:.4f}"),
                "sim_time_s": _fmt_metric(m.get("sim_time_s"), "{:.3f}"),
                "strict_hold_ticks": m.get("strict_hold_ticks", 0),
                "friction": _fmt_metric(m.get("effective_friction_min"), "{:.2f}"),
            })
        payload.append({
            "episode_id": ep["episode_id"],
            "panel": ep["panel"],
            "title": EPISODE_TITLES_KO.get(ep["episode_id"], ep["episode_id"]),
            "desc": (
                f"{ep['expected_steps']}단 · 진입 {ep['approach_m']:.2f} m · "
                f"지령 {ep['speed_m_s']:.2f} m/s · 마찰 {ep['terrain_friction']:g} · "
                f"30 Hz 깊이 지연 {ep['depth_delay_exposures']}프레임 · 시드 {ep['seed']}"
            ),
            "video": mp4_rel,
            "poster": poster_rel,
            "completed_count": n_comp,
            "model_count": len(model_names),
            "models": rows,
        })

    models_header = "   ·   ".join(
        f"{name}  {sum(it['models'][i]['completion'] for it in payload)}/{len(items)}"
        for i, name in enumerate(model_names)
    )
    page = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 계단 보행 비교 (MuJoCo 3.2.3)</title>
<style>
  :root {{
    --bg: #0e181e; --panel: #15242d; --card: #1b2f3a; --border: #2e4856;
    --text: #edf5f8; --muted: #9eb7c2; --teal: #58e0c0; --amber: #ffc466; --coral: #f87676;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--text); font: 15px/1.5 "Noto Sans CJK KR", system-ui, sans-serif; }}
  header {{ background: var(--panel); border-bottom: 1px solid var(--border); padding: 16px 24px; display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 10px; }}
  header h1 {{ margin: 0; font-size: 21px; }}
  header .sub {{ color: var(--teal); font-weight: 600; font-size: 14px; }}
  .layout {{ display: grid; grid-template-columns: 310px 1fr; min-height: calc(100vh - 64px); }}
  aside {{ background: var(--panel); border-right: 1px solid var(--border); padding: 14px; overflow-y: auto; }}
  aside h2 {{ font-size: 13px; letter-spacing: .04em; text-transform: uppercase; color: var(--muted); margin: 10px 4px 8px; }}
  .ep-btn {{ width: 100%; text-align: left; background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-bottom: 8px; cursor: pointer; display: block; transition: border-color .15s, background .15s; }}
  .ep-btn:hover {{ border-color: var(--teal); }}
  .ep-btn[aria-pressed="true"] {{ background: #1e3d49; border-color: var(--teal); box-shadow: 0 0 0 1px var(--teal) inset; }}
  .ep-btn .top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; font-weight: 700; font-size: 13.5px; }}
  .ep-btn .id {{ color: var(--muted); font-size: 12px; margin-top: 2px; font-family: ui-monospace, monospace; }}
  .pill {{ font-size: 11px; padding: 2px 7px; border-radius: 99px; font-weight: 700; white-space: nowrap; }}
  .pill.good {{ background: rgba(88,224,192,.18); color: var(--teal); }}
  .pill.warn {{ background: rgba(255,196,102,.18); color: var(--amber); }}
  .pill.bad {{ background: rgba(248,118,118,.18); color: var(--coral); }}
  main {{ padding: 18px 24px 36px; width: 100%; min-width: 0; max-width: 1968px; margin: 0 auto; }}
  .meta-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; }}
  .meta-head h2 {{ margin: 0; font-size: 20px; }}
  .meta-desc {{ color: var(--muted); font-size: 13.5px; margin: 2px 0 12px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .ctrl {{ background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 10px; font-size: 13px; cursor: pointer; }}
  .ctrl.active, .ctrl:hover {{ border-color: var(--teal); color: var(--teal); }}
  video {{ width: 100%; border-radius: 10px; background: #000; border: 1px solid var(--border); display: block; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 16px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; font-size: 13.5px; }}
  th, td {{ padding: 9px 11px; border-bottom: 1px solid var(--border); text-align: right; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ background: var(--card); color: var(--muted); font-weight: 600; font-size: 12.5px; }}
  tr:last-child td {{ border-bottom: none; }}
  .ok {{ color: var(--teal); font-weight: 700; }}
  .fail {{ color: var(--amber); font-weight: 700; }}
  .err {{ color: var(--coral); font-weight: 700; }}
  .links {{ margin-top: 10px; display: flex; gap: 16px; font-size: 13px; }}
  .links a {{ color: var(--teal); text-decoration: none; }}
  .links a:hover {{ text-decoration: underline; }}
  .summary-wrap {{ margin-top: 24px; }}
  .table-scroll {{ overflow-x: auto; }}
  th, td {{ white-space: nowrap; font-variant-numeric: tabular-nums; }}
  #all-table tbody tr:hover, #all-table tbody tr.selected {{ background: #1e3d49; }}
  .links {{ flex-wrap: wrap; align-items: center; gap: 8px 16px; }}
  .links .frames {{ margin-left: auto; display: flex; align-items: center; gap: 6px; }}
  .note {{ color: var(--muted); font-size: 13px; margin-top: 10px; }}
  .sub {{ white-space: pre-wrap; }}
  .ep-btn {{ word-break: keep-all; }}
  .meta-desc {{ word-break: keep-all; }}
  @media (max-width: 1140px) {{
    .layout {{ display: block; }}
    aside {{ display: flex; gap: 10px; align-items: stretch; overflow-x: auto; padding: 10px 14px; }}
    aside h2 {{ display: none; }}
    .ep-btn {{ flex: 0 0 265px; margin: 0; }}
    header, main {{ padding: 14px; }}
    .links .frames {{ margin-left: 0; }}
    .controls {{ gap: 4px; }}
    .ctrl {{ padding: 6px 8px; }}
  }}
  .summary-wrap h3 {{ font-size: 15px; color: var(--muted); margin: 0 0 8px; }}
</style>
</head>
<body>
<header>
  <h1>G1 계단 보행 비교</h1>
  <div class="sub">완주 &nbsp; {html.escape(models_header)}</div>
</header>
<div class="layout">
  <aside id="nav" aria-label="환경 선택"><h2>평가 환경 &nbsp; {len(items)}</h2></aside>
  <main>
    <div class="meta-head">
      <h2 id="title"></h2>
      <div class="controls">
        <button class="ctrl" id="prev">← 이전</button>
        <button class="ctrl" id="next">다음 →</button>
        <span style="color:var(--muted);font-size:12px;margin:0 4px;">배속</span>
        <button class="ctrl spd" data-r="0.25">0.25×</button>
        <button class="ctrl spd" data-r="0.5">0.5×</button>
        <button class="ctrl spd active" data-r="1">1×</button>
        <button class="ctrl spd" data-r="1.5">1.5×</button>
        <button class="ctrl spd" data-r="2">2×</button>
      </div>
    </div>
    <div class="meta-desc" id="desc"></div>
    <video id="player" controls playsinline preload="metadata"></video>
    <div class="links">
      <a id="mp4-link" target="_blank" rel="noopener">MP4 열기 ↗</a>
      <a href="compare_report.csv" download>비교표 CSV ↓</a>
      <div class="frames">
        <button class="ctrl" id="back">−1 프레임</button>
        <button class="ctrl" id="forward">+1 프레임</button>
        <button class="ctrl" aria-pressed="false" id="loop">반복</button>
      </div>
    </div>
    <div class="table-scroll">
    <table id="metric-table">
      <thead>
        <tr>
          <th>모델</th><th>판정</th><th>통과</th><th>통과율</th>
          <th title="edge_violation_rate">모서리 침범률</th><th>미끄러짐 (m/s)</th><th>행동 변화량</th>
          <th>최대 토크비</th><th>정지 틱</th><th>종료 (s)</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
    </div>
    <div class="note">모서리 침범률은 발이 디딤판을 지지할 때 발바닥이 15 mm 여유 구간을 침범한 비율입니다. 완주하려면 모든 단을 순서대로 통과하고 도착 지점에서 1초(500틱) 동안 정지해야 합니다.</div>
    <div class="summary-wrap">
      <h3>전체 환경 결과</h3>
      <div class="table-scroll">
      <table id="all-table">
        <thead>
          <tr><th>환경</th><th>패널</th>{"".join(f"<th>{html.escape(m)}</th>" for m in model_names)}</tr>
        </thead>
        <tbody></tbody>
      </table>
      </div>
      <div class="note">MuJoCo 3.2.3 · 물리 500 Hz · 정책 50 Hz · 깊이 30 Hz · 영상 {FPS} fps</div>
    </div>
  </main>
</div>
<script>
const ITEMS = {json.dumps(payload, ensure_ascii=False)};
let cur = 0;
let rate = 1;
const nav = document.getElementById('nav');
const player = document.getElementById('player');
const titleEl = document.getElementById('title');
const descEl = document.getElementById('desc');
const mp4Link = document.getElementById('mp4-link');
const tbody = document.querySelector('#metric-table tbody');
const allBody = document.querySelector('#all-table tbody');

const buttons = ITEMS.map((it, i) => {{
  const b = document.createElement('button');
  b.className = 'ep-btn';
  const cls = it.completed_count === it.model_count ? 'good' : (it.completed_count > 0 ? 'warn' : 'bad');
  b.innerHTML = `<div class="top"><span>${{it.title}}</span><span class="pill ${{cls}}">${{it.completed_count}}/${{it.model_count}} 완주</span></div><div class="id">${{it.episode_id}}</div>`;
  b.onclick = () => select(i, true);
  nav.appendChild(b);
  return b;
}});

ITEMS.forEach((it, i) => {{
  const tr = document.createElement('tr');
  tr.style.cursor = 'pointer';
  tr.onclick = () => {{
    select(i, true);
    titleEl.scrollIntoView({{block:'start'}});
  }};
  const cells = it.models.map(m => {{
    const cls = m.completion ? 'ok' : (m.termination_reason === 'runtime_error' ? 'err' : 'fail');
    return `<td class="${{cls}}">${{m.completion ? '완주' : m.termination_ko}} (${{m.passed_steps}}단, 침범 ${{m.edge_violation_rate}})</td>`;
  }}).join('');
  tr.innerHTML = `<td><strong>${{it.title}}</strong></td><td>${{it.panel}}</td>${{cells}}`;
  allBody.appendChild(tr);
}});

function select(idx, autoplay) {{
  cur = (idx + ITEMS.length) % ITEMS.length;
  const it = ITEMS[cur];
  buttons.forEach((b, j) => b.setAttribute('aria-pressed', String(j === cur)));
  Array.from(allBody.rows).forEach((tr, j) => tr.classList.toggle('selected', j === cur));
  if (nav.scrollWidth > nav.clientWidth) nav.scrollLeft = buttons[cur].offsetLeft - 14;
  titleEl.textContent = it.title;
  descEl.textContent = it.desc;
  player.poster = it.poster;
  player.src = it.video;
  player.playbackRate = rate;
  mp4Link.href = it.video;
  tbody.innerHTML = it.models.map(m => {{
    const cls = m.completion ? 'ok' : (m.termination_reason === 'runtime_error' ? 'err' : 'fail');
    const tag = m.completion ? '완주' : `실패 · ${{m.termination_ko}}`;
    return `<tr>
      <td><strong>${{m.model}}</strong></td>
      <td class="${{cls}}">${{tag}}</td>
      <td>${{m.passed_steps}}</td>
      <td>${{m.pass_rate === "NA" ? "NA" : (100*m.pass_rate).toFixed(1)+"%"}}</td>
      <td>${{m.edge_violation_rate}}</td>
      <td>${{m.mean_feet_slide}}</td>
      <td>${{m.mean_action_rate}}</td>
      <td>${{m.peak_torque_ratio}}</td>
      <td>${{m.strict_hold_ticks}}/500</td>
      <td>${{m.sim_time_s}}</td>
    </tr>`;
  }}).join('');
  if (autoplay) player.play().catch(() => {{}});
}}

document.getElementById('prev').onclick = () => select(cur - 1, true);
document.getElementById('next').onclick = () => select(cur + 1, true);
document.querySelectorAll('.spd').forEach(btn => {{
  btn.onclick = () => {{
    rate = parseFloat(btn.dataset.r);
    player.defaultPlaybackRate = player.playbackRate = rate;
    document.querySelectorAll('.spd').forEach(x => x.classList.toggle('active', x === btn));
  }};
}});
function stepFrame(direction) {{
  if (!Number.isFinite(player.duration)) return;
  player.pause();
  const frame = Math.floor(player.currentTime * {FPS} + 1e-6) + direction;
  player.currentTime = Math.max(0, Math.min(player.duration - 0.5/{FPS}, (frame + 0.001)/{FPS}));
}}
document.getElementById('back').onclick = () => stepFrame(-1);
document.getElementById('forward').onclick = () => stepFrame(1);
document.getElementById('loop').onclick = e => {{
  player.loop = !player.loop;
  e.currentTarget.setAttribute('aria-pressed', String(player.loop));
  e.currentTarget.classList.toggle('active', player.loop);
}};
window.addEventListener('keydown', e => {{
  if (e.target.tagName === 'INPUT' || e.target === player) return;
  if (e.key === 'ArrowLeft') select(cur - 1, true);
  else if (e.key === 'ArrowRight') select(cur + 1, true);
  else if (e.key === ' ') {{ e.preventDefault(); player.paused ? player.play() : player.pause(); }}
}});
select(0, false);
</script>
</body>
</html>
"""
    gallery_path.write_text(page, encoding="utf-8")
    print(f"\nSaved interactive gallery: {gallery_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="*",
        metavar="NAME=PATH",
        help="default: public_stair=./models/public_stair gpu0_u100=./models/gpu0_u100 gpu1_u100=./models/gpu1_u100",
    )
    parser.add_argument("--episodes", nargs="*", default=DEFAULT_EPISODES, help="episode_ids to compare side-by-side")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-sim", action="store_true", help="skip run_compare.py and compose from already-recorded episodes")
    parser.add_argument("--force-sim", action="store_true", help="re-run physics even if verified episodes already exist")
    parser.add_argument("--force-render", action="store_true", help="re-render comparison MP4s even if cached")
    args = parser.parse_args()

    models = _parse_models(args.models)
    model_names = [name for name, _ in models]
    if len(set(model_names)) != len(models) or not args.episodes:
        parser.error("Select unique model names and at least one episode")
    if any(not re.fullmatch(r"[\w-][\w.-]*", value) for value in model_names + args.episodes):
        parser.error("Invalid model or episode name")
    if len(set(args.episodes)) != len(args.episodes):
        parser.error("Episode IDs must be unique")
    matrix_path = args.matrix.resolve()
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    by_id = {e["episode_id"]: e for e in matrix["episodes"]}
    missing_eps = [eid for eid in args.episodes if eid not in by_id]
    if missing_eps:
        raise ValueError(f"Unknown episode_id(s): {missing_eps}")
    ep_specs = [by_id[eid] for eid in args.episodes]

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_sim:
        cmd = [
            sys.executable,
            str(HERE / "run_compare.py"),
            "--models",
            *[f"{name}={path}" for name, path in models],
            "--matrix", str(matrix_path),
            "--output-dir", str(output_dir),
            "--episodes", *args.episodes,
            "--workers", str(args.workers),
        ]
        if not args.force_sim:
            cmd.append("--reuse-existing")
        print(f"=== Step 1: Running MuJoCo evaluation for {len(models)} models & {len(ep_specs)} episodes ===", flush=True)
        subprocess.run(cmd, check=True)

    grid_dir = output_dir / "compare_grids"
    print(f"\n=== Step 2: Composing {len(ep_specs)} side-by-side comparison MP4(s) ({' | '.join(model_names)}) ===", flush=True)
    items = []
    for ep in ep_specs:
        mp4_path, poster_path, sources = render_grid_video(
            ep, model_names, output_dir, grid_dir, force=args.force_render
        )
        items.append((
            ep,
            str(mp4_path.relative_to(output_dir)),
            str(poster_path.relative_to(output_dir)) if poster_path.is_file() else "",
            [{key: s[key] for key in ("model", "metrics")} for s in sources],
        ))

    gallery_path = output_dir / "compare_gallery.html"
    build_gallery_html(gallery_path, ep_specs, model_names, items)


if __name__ == "__main__":
    main()
