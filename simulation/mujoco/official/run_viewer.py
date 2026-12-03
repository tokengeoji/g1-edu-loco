# Author: Codex (IIC)
"""Run the stock Unitree script and allow MuJoCo 3.2.3 to release its window."""

import runpy
import sys
import threading

import mujoco.viewer


if __name__ == "__main__":
    sys.argv.pop(0)
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        # Handle.close() requests exit; its daemon render thread still owns GLFW.
        for thread in threading.enumerate():
            if getattr(thread, "_target", None) is mujoco.viewer._launch_internal:
                thread.join()
