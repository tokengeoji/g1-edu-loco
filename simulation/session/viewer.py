# Author: Codex (IIC)
"""A single GLFW window for the models loaded by a simulation session."""

import glfw
import mujoco
import numpy as np


class SessionViewer:
    def __init__(self):
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed. Check DISPLAY and X11 access.")
        # MuJoCo uses OpenGL's compatibility profile for its native renderer.
        glfw.default_window_hints()
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 2)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
        self.window = glfw.create_window(1100, 700, "G1 MuJoCo session", None, None)
        if not self.window:
            raise RuntimeError("Could not create the MuJoCo window. Check DISPLAY and OpenGL.")
        glfw.make_context_current(self.window)
        glfw.swap_interval(0)
        self.context = self.model = None
        self.camera = mujoco.MjvCamera()
        self.options = mujoco.MjvOption()
        self.head = mujoco.MjvCamera()
        self.head.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.head.fixedcamid = -1
        self.show_depth = False
        self.cursor = glfw.get_cursor_pos(self.window)
        glfw.set_key_callback(self.window, self._key)
        glfw.set_cursor_pos_callback(self.window, self._motion)
        glfw.set_scroll_callback(self.window, self._scroll)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def is_open(self):
        return bool(self.window) and not glfw.window_should_close(self.window)

    def close(self):
        if self.window:
            glfw.make_context_current(self.window)
            if self.context is not None:
                self.context.free()
                self.context = None
            glfw.destroy_window(self.window)
            self.window = None

    def set_model(self, model, data, truth=None):
        """Replace model-dependent GPU resources while retaining the native window."""
        glfw.make_context_current(self.window)
        if model is not self.model:
            scene = mujoco.MjvScene(model, maxgeom=max(2000, model.ngeom + 100))
            context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
            if self.context is not None:
                self.context.free()
            self.scene, self.context = scene, context
        self.model, self.data, self.truth = model, data, truth or {}
        self.head.fixedcamid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "iic_head_depth")
        self.show_depth = False
        self._reset_view()

    def _reset_view(self):
        mujoco.mjv_defaultFreeCamera(self.model, self.camera)
        if self.truth:
            end = self.truth.get("end_x_m", 0)
            height = self.truth.get("landing_z_m", 0)
            self.camera.lookat[:] = (end / 2, 0, max(0.55, height / 2))
            self.camera.distance = max(3.8, self.truth.get("landing_end_x_m", 0) * 1.3, height * 2)
            self.camera.azimuth = 110
            self.camera.elevation = -18

    def _key(self, window, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(window, True)
        elif self.model is not None and key == glfw.KEY_HOME:
            self._reset_view()
        elif self.head.fixedcamid >= 0:
            if key == glfw.KEY_H:
                if self.camera.type == mujoco.mjtCamera.mjCAMERA_FREE:
                    self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    self.camera.fixedcamid = self.head.fixedcamid
                else:
                    self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            elif key == glfw.KEY_D:
                self.show_depth = not self.show_depth

    def _motion(self, window, x, y):
        old_x, old_y = self.cursor
        self.cursor = x, y
        if self.model is None or self.camera.type != mujoco.mjtCamera.mjCAMERA_FREE:
            return
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_V
        else:
            return
        height = max(1, glfw.get_window_size(window)[1])
        mujoco.mjv_moveCamera(self.model, action, (x - old_x) / height, (y - old_y) / height,
                              self.scene, self.camera)

    def _scroll(self, window, x, y):
        if self.model is not None and self.camera.type == mujoco.mjtCamera.mjCAMERA_FREE:
            mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.05 * y,
                                  self.scene, self.camera)

    def _draw_depth(self, width, height):
        # Preserve the camera's aspect ratio at small viewport sizes.
        scale = min(1.0, (width - 16) / 212, (height - 16) / 120,
                    self.context.offWidth / 212, self.context.offHeight / 120)
        if scale < 0.25:
            return
        w, h = int(212 * scale), int(120 * scale)
        inset = mujoco.MjrRect(0, 0, w, h)
        mujoco.mjv_updateCamera(self.model, self.data, self.head, self.scene)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        try:
            self.context.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
            mujoco.mjr_render(inset, self.scene, self.context)
            depth = np.empty((h, w), dtype=np.float32)
            mujoco.mjr_readPixels(None, depth, inset, self.context)
        finally:
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.context)
            mujoco.mjv_updateCamera(self.model, self.data, self.camera, self.scene)
        near = self.model.vis.map.znear * self.model.stat.extent
        far = self.model.vis.map.zfar * self.model.stat.extent
        metres = (near * far) / (near + depth * (far - near))
        # Same ideal pinhole depth range and grayscale as the camera bench.
        valid = (metres >= 0.2) & (metres <= 5.0)
        gray = np.where(valid, 1 + np.rint(254 * (5.0 - metres) / 4.8), 0).astype(np.uint8)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        mujoco.mjr_drawPixels(rgb.ravel(), None, mujoco.MjrRect(8, 8, w, h), self.context)

    def draw(self, status=""):
        """Poll X11 events and render the most recent data on the session thread."""
        if not self.is_open():
            return
        glfw.poll_events()
        if not self.is_open() or self.model is None:
            return
        width, height = glfw.get_framebuffer_size(self.window)
        if not width or not height:
            return
        # A camera capture may have switched to a different OpenGL context.
        glfw.make_context_current(self.window)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.context)
        viewport = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjv_updateScene(self.model, self.data, self.options, None, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(viewport, self.scene, self.context)
        if self.show_depth:
            self._draw_depth(width, height)
        help_text = "Drag orbit / right-drag pan / wheel zoom / Home reset / Q close"
        if self.head.fixedcamid >= 0:
            help_text += "\nH head camera / D head depth (0.2-5 m, bright = near)"
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           viewport, (status + "\n" + help_text).strip(), "", self.context)
        glfw.swap_buffers(self.window)
