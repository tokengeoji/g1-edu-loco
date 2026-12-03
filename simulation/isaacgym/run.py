# Author: Codex (IIC)
"""Serve a single G1 session. Each prepared PhysX scene has its own native process."""
from functools import partial
import fcntl
import multiprocessing
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys

from simulation.session.client import socket_path
from simulation.session.recording import Recorder
from simulation.session.server import command_loop


def worker_entry(channel, visible, terrain, options, epoch):
    try:
        from .world import run_worker
        run_worker(channel, visible, terrain, options, epoch)
    except Exception as error:
        try:
            channel.send(("error", str(error)))
        except (OSError, ValueError):
            pass
        raise


class Session:
    """The public command socket and recorder survive GPU scene replacement."""
    methods = {"step", "key", "move", "set_mode", "set_idle_controller", "stop", "pause", "resume",
               "status", "health", "capture_camera", "set_waist", "set_fsm_id", "set_velocity",
               "set_balance_mode"}

    def __init__(self, visible):
        self.process = self.channel = None
        self.sport = None
        self.start(visible, "flat", {}, 0)

    def start(self, visible, terrain, options, epoch):
        # Spawning avoids inheriting a CUDA context. The native SDK can segfault when
        # constructing several full GPU scenes sequentially in one process.
        context = multiprocessing.get_context("spawn")
        self.channel, child = context.Pipe()
        self.process = context.Process(target=worker_entry, args=(child, visible, terrain, options, epoch))
        self.process.start()
        child.close()
        try:
            _, (self.metadata, status) = self.receive()
        except BaseException:
            self.close()
            raise
        self.model = self.process.pid
        return status

    def close(self):
        if self.process is None:
            return
        try:
            if self.process.is_alive():
                self.channel.send(("close", (), {}))
        except OSError:
            pass
        finally:
            self.channel.close()
            self.process.join(4)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(2)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join()
            self.process.close()
            self.process = self.channel = None

    def receive(self):
        try:
            kind, result = self.channel.recv()
        except (EOFError, OSError) as error:
            raise RuntimeError("Isaac Gym physics process exited. Check the container log.") from error
        if kind == "error":
            raise ValueError(result)
        return kind, result

    def call(self, method, *args, **fields):
        if self.sport is not None and self.sport.poll() is not None:
            raise RuntimeError(f"Isaac Gym SDK2 sport service exited with code {self.sport.returncode}")
        self.channel.send((method, args, fields))
        _, result = self.receive()
        return result

    def __getattr__(self, name):
        if name in self.methods:
            return partial(self.call, name)
        raise AttributeError(name)

    def set_scene(self, terrain, **settings):
        self.channel.send(("set_scene", (terrain,), settings))
        kind, state = self.receive()
        if kind == "ok":
            return state
        if kind != "new_scene":
            raise RuntimeError(f"Unexpected response while preparing terrain: {kind}")
        return self.replace(state["viewer_open"], terrain, settings, state["pose_epoch"])

    def set_viewer(self, visible=True):
        self.channel.send(("set_viewer", (), {"visible": visible}))
        kind, state = self.receive()
        if kind == "ok":
            return state
        if kind != "reopen":
            raise RuntimeError(f"Unexpected response while opening viewer: {kind}")
        terrain, settings, epoch = state
        result = self.replace(True, terrain, settings, epoch)
        result["viewer_reopened_with_pose_reset"] = True
        return result

    def replace(self, visible, terrain, settings, epoch):
        self.close()
        try:
            return self.start(visible, terrain, settings, epoch)
        except (ValueError, RuntimeError, OSError) as error:
            self.start(visible, "flat", {}, epoch)
            raise RuntimeError(f"Could not load the requested course. Returned to flat: {error}") from error


class IsaacRecorder(Recorder):
    def engine_metadata(self, world):
        return world.metadata


def main():
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        from .world import get_args
        get_args()
        return
    path = socket_path()
    use_sport = os.environ.get("G1_SIM_LOCO_SERVICE") == "1"
    if use_sport:
        from .teleop import check_simulator_network
        check_simulator_network()
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    with path.with_suffix(".lock").open("a") as lock, socket.socket(socket.AF_UNIX) as listener:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path.unlink(missing_ok=True)
        world = Session(visible="--headless" not in sys.argv[1:])
        try:
            recorder = IsaacRecorder(Path(os.environ.get("G1_SIM_RUNS_DIR", "/workspace/runs")))
            listener.bind(str(path))
            path.chmod(0o600)
            listener.listen(16)
            def terminate(signum, frame):
                raise SystemExit(0)
            signal.signal(signal.SIGTERM, terminate)
            try:
                if use_sport:
                    world.sport = subprocess.Popen(["g1-isaac-loco-service"],
                                                   env=dict(os.environ, G1_SIM_SOCKET=str(path)))
                print("G1 · Isaac Gym ready · FSM 502 · g1 teleop", flush=True)
                command_loop(world, None, listener, recorder)
            finally:
                if world.sport is not None:
                    world.sport.terminate()
                    try:
                        world.sport.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        world.sport.kill()
                        world.sport.wait()
                    world.sport = None
                if recorder.active:
                    recorder.stop(world, reason="shutdown")
        finally:
            path.unlink(missing_ok=True)
            world.close()


if __name__ == "__main__":
    main()
