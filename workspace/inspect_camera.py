# Author: Codex (IIC)
"""Summarize a live camera capture and visualize the frames used for stair inference."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def depth_summary(label, metres):
    valid = metres[np.isfinite(metres)]
    print(f"{label} | 유효 {valid.size}/{metres.size} 픽셀", end="")
    if valid.size:
        print(f" | 최소 {valid.min():.3f} m · 중앙값 {np.median(valid):.3f} m · 최대 {valid.max():.3f} m", end="")
    print()


def save_frames(path, frames, times):
    width, height = frames.shape[2] * 5, frames.shape[1] * 5
    canvas = Image.new("L", (4 * width, 2 * (height + 18) + 20), color=32)
    draw = ImageDraw.Draw(canvas)
    for index, (frame, timestamp) in enumerate(zip(frames, times)):
        left, top = (index % 4) * width, (index // 4) * (height + 18)
        pixels = Image.fromarray(np.rint(255 * frame).astype(np.uint8))
        canvas.paste(pixels.resize((width, height), Image.Resampling.NEAREST), (left, top))
        draw.text((left + 3, top + height + 2), f"{index + 1}   t = {timestamp:.3f} s", fill=255)
    draw.text((3, canvas.height - 16), "ONNX depth input   |   dark = 0, bright = 1   |   oldest to newest", fill=255)
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="capture directory, e.g. runs/stairs-01")
    args = parser.parse_args()
    folder = args.run / "depth"
    if not (folder / "capture.json").is_file():
        parser.error(f"{folder}/capture.json 파일이 필요합니다. g1 camera capture로 저장한 실험 경로를 입력하세요.")
    capture = json.loads((folder / "capture.json").read_text())
    head, policy = capture["inspection_camera"], capture["policy_camera"]
    print(f'{capture["terrain"]} · {capture["controller_backend"]} · 머리 카메라 t={capture["sim_time_s"]:.3f} s')
    z16 = np.load(folder / head["raw_depth_file"], allow_pickle=False)
    depth_summary("관측용 머리 카메라", np.where(z16, z16 * head["depth_scale_m"], np.nan))
    if policy["status"] == "unused_by_controller":
        print("현재 제어기는 카메라를 입력으로 사용하지 않습니다.")
        return
    if policy["status"] == "awaiting_first_inference":
        print("계단 정책이 첫 추론을 기다립니다. g1 resume 후 다시 캡처하세요.")
        return
    raw = np.load(folder / policy["raw_axial_m"]["file"], allow_pickle=False)
    depth_summary("계단 정책 카메라 (전처리 전)", raw)
    batch = np.load(folder / policy["encoder_input"]["file"], allow_pickle=False)
    times = policy["frame_sim_times_s"]
    print(f"ONNX 입력 {list(batch.shape)} {batch.dtype} · 값 {batch.min():.3f}~{batch.max():.3f} · "
          f"프레임 시각 {times[0]:.3f}~{times[-1]:.3f} s")
    preview = folder / "policy_frames.png"
    save_frames(preview, batch[0], times)
    print(preview)


if __name__ == "__main__":
    main()
