# Author: Codex (IIC)
"""Render measured, accepted qpos samples from the PPO 94 MuJoCo rollouts."""
import argparse
import bisect
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(HERE / ".render-lib"))

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LABELS = {"up": "상승", "down": "하강", "continuous": "상승 후 연속 하강"}
TERMINATIONS = {
    "hardware_limit_exceeded": "관절 한계 도달",
    "course_exit": "코스 이탈",
    "fall": "낙상",
    "landing_reached": "도착면 진입",
    "landing_stabilized": "도착면 정지 완료",
    "time_limit": "제한 시간 종료",
    "incomplete_descent": "하강 지지 순서 미완료",
    "incomplete_ascent": "상승 지지 순서 미완료",
    "incomplete_continuous": "연속 코스 미완료",
}
W, H = 1080, 608
TOP, SCENE_H, FPS = 66, 480, 25
FFMPEG = shutil.which("ffmpeg") or "/home/jsj/miniconda3/envs/g1-rpl-original-sim/bin/ffmpeg"
DARK = (19, 35, 43)
WHITE = (242, 247, 249)
SOFT = (177, 197, 203)
TEAL = (101, 217, 192)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
fonts = {(size, bold): ImageFont.truetype(BOLD if bold else FONT, size, index=1)
         for size, bold in [(24, True), (19, False), (16, False), (15, False), (26, True)]}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def outcome_text(result):
    return TERMINATIONS.get(result["outcome"], result["outcome"])


def render(folder):
    label = LABELS[folder.name]
    report = json.loads((folder / "result.json").read_text())
    course = report["course"]
    scene = folder / "scene.mjb"
    replay_path = folder / "replay.npz"
    with np.load(replay_path, allow_pickle=False) as npz:
        qpos, times = npz["qpos"], npz["time"]
    if report.get("mujoco_version", mujoco.__version__) != mujoco.__version__:
        raise ValueError("MJB render version must match the episode")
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
    height = f"{100*course['riser_height_m']:g} cm"
    step_count = course["step_count"]
    stairs = f"{step_count}단 상승 · {step_count}단 하강" if folder.name == "continuous" else f"{step_count}단"
    geometry = f"{height}   /   {stairs}   /   디딤면 {100*course['going_m']:g} cm"
    terminal = outcome_text(report)
    audit = next(e for e in json.loads((HERE/"outcome-audit.json").read_text())["episodes"] if e["run_id"] == folder.name)
    assert report["outcome"] == audit["outcome"]
    levels = " · ".join(f"{'상승' if flight == 'up' else '하강'} {data['load_and_slip']['levels']}/{step_count}단"
                        for flight,data in audit["flights"].items())
    evidence = terminal
    if report["outcome"] == "landing_stabilized":
        evidence = f"MuJoCo 정지 판정 {audit['terminal_hold_s']:.1f}초"
    elif report["outcome"] == "course_exit":
        forces = audit["direct_termination_evidence"].get("floor_left_right_force_n")
        if forces and forces[0] > 0 and forces[1] == 0:
            evidence = "왼발이 코스 밖 바닥에 닿음"
    elif report["outcome"] == "hardware_limit_exceeded":
        bad = audit["direct_termination_evidence"].get("rejected_violations") or []
        if bad and bad[0]["joint"] == "waist_roll_joint":
            evidence = "허리 롤 관절 한계 도달"
    summary = levels + "  ·  " + evidence
    reject_file = folder / "rejected_step.json"
    violation = ""
    if reject_file.is_file():
        bad = json.loads(reject_file.read_text()).get("violations", [])
        if bad:
            violation = bad[0]["joint"].replace("_joint", "")
    start_x = float(qpos[0, 0])
    target = folder / "replay.mp4"
    temp = folder / "replay.writing.mp4"
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-vcodec",
           "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{W}x{H}", "-framerate", str(FPS),
           "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-threads", "3",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)]
    with mujoco.Renderer(model, height=SCENE_H, width=W) as renderer:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            try:
                for i, index in enumerate(chosen):
                    t = float(times[index])
                    data.qpos[:] = qpos[index]
                    data.time = t
                    mujoco.mj_forward(model, data)
                    torso = data.body("torso_link").xpos
                    cam.lookat[:] = [torso[0] + .32, .15 * torso[1], max(.54, torso[2] - .15)]
                    renderer.update_scene(data, camera=cam)
                    viewport = Image.fromarray(renderer.render())
                    frame = Image.new("RGB", (W, H), DARK)
                    frame.paste(viewport, (0, TOP))
                    d = ImageDraw.Draw(frame)
                    d.rectangle((0, 0, 7, TOP - 1), fill=TEAL)
                    d.text((27, 13), label, font=fonts[26, True], fill=WHITE)
                    d.text((int(d.textlength(label,font=fonts[26,True]))+54, 22), summary,
                           font=fonts[16,False], fill=SOFT)
                    d.text((W - 24, 19), "G1-EDU   /   MuJoCo   /   PPO 94",
                           anchor="rt", font=fonts[19, False], fill=TEAL)
                    d.text((25, TOP+SCENE_H+9), f"{t:05.2f} s   /   {final:05.2f} s",
                           font=fonts[24, True], fill=WHITE)
                    d.text((300, TOP+SCENE_H+15), geometry, font=fonts[16, False], fill=SOFT)
                    if i == len(chosen)-1:
                        status = terminal + (f" · {violation}" if violation else "")
                    else:
                        status = f"골반 전진  {qpos[index, 0] - start_x:+.2f} m"
                    d.text((W-24, TOP+SCENE_H+17), status, anchor="rt", font=fonts[16, False], fill=WHITE)
                    if depth is not None:
                        di = bisect.bisect_right(depth[0], t+1e-9)-1
                        if di >= 0:
                            pixels = np.rint(255 * np.clip(depth[1][di],0,1)).astype("uint8")
                            thumb = Image.fromarray(pixels).resize((144,81), Image.Resampling.NEAREST)
                            x, y = W-170, TOP+16
                            d.rounded_rectangle((x-8,y-6,x+152,y+106),radius=5,fill=DARK)
                            frame.paste(thumb,(x,y))
                            d.text((x+72,y+84),f"정책 깊이 · {depth[0][di]:.2f} s",
                                   fill=WHITE,anchor="mt",font=fonts[15, False])
                    encoder.stdin.write(frame.tobytes())
                    if i == len(chosen) // 2:
                        frame.save(folder / "preview.jpg", quality=89)
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Video encoder failed")
    temp.replace(target)
    metadata = dict(checkpoint="PPO 94", camera="Free tracking camera rendering accepted full qpos",
                    frame_rate=FPS, source_frame_index=chosen, source_sim_time_s=times[chosen].tolist(),
                    mujoco_version=mujoco.__version__, scene_sha256=digest(scene),
                    replay_sha256=digest(replay_path), mp4_sha256=digest(target),
                    terrain=folder.name, height=height, geometry=geometry, outcome=report["outcome"],
                    outcome_text=summary, violation=violation, accepted_sim_time_s=final)
    (folder / "video.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(f"{folder.name}: {len(chosen)} frames, last accepted {final:g}s", flush=True)


def gallery(root):
    episodes = [(key, root/"episodes"/key) for key in LABELS]
    metadata = [(key, json.loads((folder/"video.json").read_text())) for key,folder in episodes]
    items = []
    for key, m in metadata:
        result = m["outcome_text"]
        items.append(dict(name=LABELS[key],course=m["geometry"],result=result,
                          time=f"{m['accepted_sim_time_s']:.3f}초",video=f"episodes/{key}/replay.mp4",
                          poster=f"episodes/{key}/preview.jpg",json=f"episodes/{key}/result.json"))
    buttons = "".join(f'<button data-i="{i}" aria-pressed="{str(i==0).lower()}">{html.escape(it["name"])}</button>'
                      for i, it in enumerate(items))
    page = """<!DOCTYPE html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>G1 계단 보행 · PPO 94 · MuJoCo</title>
<style>*{box-sizing:border-box}body{margin:0;background:#10242a;color:#edf5f5;font:16px system-ui,sans-serif}main{width:min(1060px,96vw);margin:22px auto 30px}h1{font-size:clamp(24px,3.2vw,33px);margin:0 0 5px}p{color:#b7c8cb;margin:0 0 18px}nav{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}button{background:#1d353d;border:1px solid #547078;color:#e0ebed;border-radius:6px;padding:9px 16px;font:inherit;cursor:pointer}button[aria-pressed=true]{background:#91ead8;color:#122a30;border-color:#91ead8}video{background:#000;width:100%;max-height:70vh;border-radius:8px;display:block}section{margin:13px 0;display:flex;gap:8px 18px;align-items:baseline;flex-wrap:wrap}strong{color:#a4ebd7}a{color:#a4ebd7}footer{font-size:14px;color:#afc5c8}</style><main>
<h1>G1 계단 보행</h1><p>MuJoCo에서 고정된 PPO 94회차 정책으로 실행한 보행 기록</p><nav>BUTTONS</nav>
<video id="v" controls muted playsinline preload="auto"></video><section><strong id="out"></strong><span id="geom"></span><span id="time"></span><a id="log">실행 결과 JSON</a><a id="vid">MP4 열기</a></section>
<footer>영상에는 수락된 시뮬레이션 자세가 표시됩니다. 마지막 화면의 시각이 마지막 수락 상태입니다.</footer></main>
<script>const clips=DATA;const v=document.querySelector('video');const buttons=[...document.querySelectorAll('button')];function play(i){const c=clips[i];buttons.forEach((b,n)=>b.setAttribute('aria-pressed',String(n===i)));v.poster=c.poster;v.src=c.video;document.querySelector('#out').textContent=c.result;document.querySelector('#geom').textContent=c.course;document.querySelector('#time').textContent='시뮬레이션 '+c.time;document.querySelector('#log').href=c.json;document.querySelector('#vid').href=c.video;v.play().catch(()=>{});}buttons.forEach((b,i)=>b.onclick=()=>play(i));play(0);</script></html>"""
    (root/"index.html").write_text(page.replace("BUTTONS", buttons).replace("DATA",json.dumps(items,ensure_ascii=False)))
    listing = root / "clips.ffconcat"
    listing.write_text("ffconcat version 1.0\n" + "".join(f"file 'episodes/{key}/replay.mp4'\n" for key,_ in episodes))
    combined = root/"PPO94-MuJoCo.mp4"
    subprocess.run([FFMPEG, "-hide_banner","-loglevel","error","-y","-f","concat","-safe","0",
                    "-i",str(listing),"-c","copy","-movflags","+faststart",str(combined)],check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes",nargs="*",choices=list(LABELS))
    parser.add_argument("--gallery",action="store_true")
    opts = parser.parse_args()
    for key in opts.episodes:
        render(HERE / "episodes" / key)
    if opts.gallery:
        gallery(HERE)
