# Author: Codex (IIC)
"""Show or hide the worker's native Isaac Gym window without rebuilding physics."""
from contextlib import closing, contextmanager
import os
import time

from isaacgym import gymapi
from Xlib import X, Xatom, display, error


@contextmanager
def _x_display():
    try:
        with closing(display.Display()) as connection:
            yield connection
    except (error.DisplayError, error.ConnectionClosedError, error.XNoAuthError, error.XError, OSError) as exc:
        raise RuntimeError("Cannot access the Isaac Gym window. Check DISPLAY and X11 authorization.") from exc


def _owned(window, pid_atom):
    try:
        pid = window.get_full_property(pid_atom, Xatom.CARDINAL)
        return (pid is not None and list(pid.value) == [os.getpid()]
                and window.get_wm_class() == ("Isaac Gym", "Isaac Gym"))
    except error.BadWindow:
        return False


def _windows(connection):
    root = connection.screen().root
    clients = root.get_full_property(connection.intern_atom("_NET_CLIENT_LIST"), Xatom.WINDOW)
    # Managed desktops reparent clients. Xvfb without a window manager puts them at the root.
    candidates = {w.id for w in root.query_tree().children}
    if clients is not None:
        candidates.update(clients.value)
    atom = connection.intern_atom("_NET_WM_PID")
    return {xid for xid in candidates if _owned(connection.create_resource_object("window", xid), atom)}


def _change_visibility(env, visible):
    with _x_display() as connection:
        window = connection.create_resource_object("window", env.viewer_xid)
        if not _owned(window, connection.intern_atom("_NET_WM_PID")):
            env.viewer_native_closed = True
            return
        if visible:
            window.map()
        else:
            window.unmap()
        connection.sync()


def set_viewer(env, visible):
    if type(visible) is not bool:
        raise ValueError("visible must be true or false")
    if visible == bool(env.viewer):
        return
    if not visible:
        viewer = env.viewer
        env.viewer_native_closed = env.gym.query_viewer_has_closed(viewer)
        _change_visibility(env, False)
        env.hidden_viewer, env.viewer = viewer, None
        return

    if getattr(env, "viewer_native_closed", False):
        raise RuntimeError("The native viewer closed. A new Isaac Gym scene is required.")
    if getattr(env, "hidden_viewer", None):
        _change_visibility(env, True)
        if env.viewer_native_closed:
            raise RuntimeError("The native X11 window no longer exists. A new Isaac Gym scene is required.")
        env.viewer, env.hidden_viewer = env.hidden_viewer, None
        return

    with _x_display() as connection:
        before = _windows(connection)
        viewer = env.gym.create_viewer(env.sim, gymapi.CameraProperties())
        if not viewer:
            raise RuntimeError("Isaac Gym could not open the viewer on DISPLAY.")
        # PID alone can repeat across containers. Identify just the process-owned window
        # created by this call and keep its XID even after the window has been withdrawn.
        try:
            deadline = time.monotonic() + 1.
            while True:
                created = _windows(connection) - before
                if len(created) == 1:
                    env.viewer_xid = created.pop()
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("Could not uniquely identify the new native Isaac Gym window on DISPLAY.")
                time.sleep(.02)
        except Exception:
            env.gym.destroy_viewer(viewer)
            env.viewer_native_closed = True
            raise
        env.viewer = viewer
    env.viewer_native_closed = False
    env.enable_viewer_sync = True
    env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_ESCAPE, "QUIT")
    env.gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_V, "toggle_viewer_sync")
    x, y, z = env.root_states[0, :3].tolist()
    env.set_camera([x + 2.2, y - 2.6, z + .67], [x + .15, y, z - .21])


def destroy_viewer(env):
    # Preview 4 allows only one create_viewer call per scene, including after destroy_viewer.
    viewer = env.viewer or getattr(env, "hidden_viewer", None)
    if viewer:
        env.gym.destroy_viewer(viewer)
        env.viewer = env.hidden_viewer = None
