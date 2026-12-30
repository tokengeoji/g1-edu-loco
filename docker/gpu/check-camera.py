#!/usr/bin/env python3
# Author: Codex (IIC)
"""Read D435i frames locally. Do not publish, save pixels or contact the robot."""
from contextlib import ExitStack
import os
import time
from types import SimpleNamespace

import numpy as np

from g1stairs.camera import keepalive, publish, realsense


def check(backend):
    args = SimpleNamespace(width=640, height=480, fps=30, device_index=None, color_backend=backend)
    with ExitStack() as stack:
        actual, convert = publish._color_backend(args, stack)
        if actual != backend:
            raise RuntimeError("요청한 색 변환 장치를 확인할 수 없습니다.")
        model, pipe, profiles = stack.enter_context(publish.open_camera(args, ("color", "depth"), actual))
        if realsense._enum_name(profiles["color"].format()) != "yuyv":
            raise RuntimeError("D435i 기본 YUYV 형식 미확인")
        depth_ids, color_ids = set(), set()
        until = time.monotonic() + 8.
        while time.monotonic() < until:
            ready, frames = pipe.try_wait_for_frames(500)
            if not ready:
                continue
            depth, color = frames.get_depth_frame(), frames.get_color_frame()
            if depth and color:
                raw = np.asanyarray(depth.get_data())
                if raw.shape != (480, 640) or raw.dtype != np.uint16:
                    raise RuntimeError("D435i 깊이 형식 오류")
                mm = publish.depth_millimetres(raw, depth.get_units())
                bgr = publish._yuyv_to_bgr(np.asanyarray(color.get_data()), 480, 640, convert)
                if mm.any():
                    depth_ids.add(depth.get_frame_number())
                if bgr.shape == (480, 640, 3) and bgr.dtype == np.uint8 and bgr.max() > bgr.min():
                    color_ids.add(color.get_frame_number())
                if min(len(depth_ids), len(color_ids)) >= 30:
                    print(f"{model} · 640×480 · {actual} · BGR8 {len(color_ids)} · depth {len(depth_ids)}")
                    return
        raise RuntimeError("8초 안에 유효한 컬러·깊이 영상 각 30장 수신 실패")


if __name__ == "__main__":
    if keepalive.active():
        raise SystemExit(keepalive.check(20))
    if os.environ.get("G1_CAMERA_COLOR_BACKEND") != "cuda":
        raise SystemExit("통합 이미지의 기본 색 변환 설정이 cuda가 아닙니다.")
    check("cuda")
