# Author: Codex (IIC)
"""Controls and overlays for inspecting a policy run in the MuJoCo viewer."""
from queue import Empty, SimpleQueue
import time

import mujoco
import mujoco.viewer
import numpy as np


class PolicyView:
    def __init__(self, robot, show_depth):
        self.robot = robot
        self.show_depth = show_depth
        self.keys = SimpleQueue()
        self.running = False
        self.closed = False
        self.pending_steps = 0
        self.frame = None
        self.frame_time = None
        self.handle = None

    def __enter__(self):
        self.handle = mujoco.viewer.launch_passive(
            self.robot.model, self.robot.data, key_callback=self.keys.put,
            show_left_ui=False, show_right_ui=False,
        )
        with self.handle.lock():
            course_end = self.robot.truth.get("landing_end_x_m", 3.0)
            self.handle.cam.lookat[:] = [course_end * 0.45, 0, 0.65]
            self.handle.cam.distance = max(3.8, course_end * 1.45)
            self.handle.cam.azimuth = 112
            self.handle.cam.elevation = -16
        print("MuJoCo 창을 클릭하세요. Space 시작/일시정지 · N 20 ms 한 스텝 · Q 종료", flush=True)
        return self

    def __exit__(self, *exc):
        self.handle.close()

    def read_keys(self):
        while True:
            try:
                key = self.keys.get_nowait()
            except Empty:
                return
            if key in (ord("Q"), 256):
                self.closed = True
            elif key == ord(" "):
                self.running = not self.running
                self.pending_steps = 0
            elif key == ord("N"):
                # Native N toggles island colouring. Preserve the normal robot colours.
                with self.handle.lock():
                    self.handle.opt.flags[mujoco.mjtVisFlag.mjVIS_ISLAND] = False
                self.running = False
                self.pending_steps += 1

    def draw(self, status):
        if not self.handle.is_running():
            return
        info = f"{status}   sim {self.robot.data.time:.3f} s\nSpace play/pause   N step (20 ms)   Q close"
        texts = [(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, info, "")]
        if self.show_depth:
            title = "No policy sample yet"
            if self.frame is not None:
                vp = self.handle.viewport
                if vp and vp.width >= 64 and vp.height >= 110:
                    scale = max(1, min(8, (vp.width - 16) // 64, (vp.height - 30) // 54))
                    gray = np.rint(255 * self.frame).astype(np.uint8)
                    image = np.repeat(np.repeat(gray, scale, 0), scale, 1)
                    rgb = np.repeat(image[:, :, None], 3, axis=2)
                    height, width = image.shape
                    self.handle.set_images((mujoco.MjrRect(vp.left + 8, vp.bottom + 76, width, height), rgb))
                title = f"Head depth | newest ONNX input @ {self.frame_time:.3f} s"
            legend = f"{title}\nBlack 0 m   White {self.robot.camera.depth_range[1]:g} m"
            texts.append((mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, legend, ""))
        self.handle.set_texts(texts)
        self.handle.sync()

    def wait_for_step(self):
        while self.handle.is_running():
            self.read_keys()
            if self.closed:
                return False
            if self.running:
                return True
            if self.pending_steps:
                self.pending_steps -= 1
                return True
            self.draw("PAUSED")
            time.sleep(.025)
        return False

    def show_sample(self, depth, sample_time):
        self.frame = depth
        self.frame_time = sample_time
        self.draw("RUNNING" if self.running else "PAUSED")

    def hold_result(self, outcome):
        print(f"보행 계산 종료 ({outcome}). 마지막 장면에서 Q를 누르거나 창을 닫으세요.", flush=True)
        while self.handle.is_running():
            self.read_keys()
            if self.closed:
                break
            self.draw(f"FINISHED: {outcome}")
            time.sleep(.05)
