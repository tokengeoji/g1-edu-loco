# Author: Codex (IIC)
"""Own the MuJoCo world and its window on one thread, with a local command socket."""

import argparse
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path
import selectors
import socket
import subprocess
import sys
import time

from .client import SimClient, SimError, socket_path


def dispatch(world, recorder, request):
    if not isinstance(request, dict):
        raise ValueError("Expected a command object")
    args = dict(request)
    command = args.pop("command", None)
    if command == "shutdown" and not args:
        return {"closed": True}
    if command == "viewer" and hasattr(world, "set_viewer"):
        return world.set_viewer(**args)
    if command == "waist" and hasattr(world, "set_waist"):
        return world.set_waist(**args)
    if command in ("set_fsm_id", "set_velocity", "set_balance_mode") and hasattr(world, command):
        deadline = args.pop("expires_monotonic_ns", None)
        if deadline is not None and (type(deadline) is not int or time.monotonic_ns() >= deadline):
            raise ValueError("SDK command expired before reaching the physics session")
        return getattr(world, command)(**args)
    if command == "camera":
        if args.pop("action", None) != "capture" or set(args) != {"name"}:
            raise ValueError("Expected camera capture NAME")
        return world.capture_camera(recorder.runs_dir, args["name"])
    if command == "record":
        action = args.pop("action", None)
        if action == "start" and set(args) == {"name"}:
            return recorder.start(args["name"], world)
        if action == "stop" and not args:
            return recorder.stop(world)
        if action == "status" and not args:
            return {"active": recorder.active}
        raise ValueError("Expected record start NAME, record stop, or record status")
    commands = {
        "terrain": world.set_scene, "mode": world.set_mode, "move": world.move,
        "key": world.key, "status": world.status, "health": world.health,
        "pause": world.pause, "resume": world.resume, "stop": world.stop,
        "idle": world.set_idle_controller,
    }
    if command not in commands:
        raise ValueError(f"Unknown command: {command}")
    return commands[command](**args)


def command_loop(world, view, listener, recorder):
    """Advance physics and admit complete requests without waiting for a client's next byte."""
    running = True
    next_tick = next_frame = time.monotonic()
    shown_model = None
    with selectors.DefaultSelector() as events:
        events.register(listener, selectors.EVENT_READ)
        try:
            while running and (view is None or view.is_open()):
                now = time.monotonic()
                if now >= next_tick:
                    world.step()
                    if recorder.active:
                        recorder.sample(world)
                    next_tick = max(next_tick + .02, now)
                if view is not None and now >= next_frame:
                    if world.model is not shown_model:
                        view.set_model(world.model, world.data, world.truth)
                        shown_model = world.model
                    state = "paused" if world.paused else "running"
                    fsm = world.fsm_id if world.fsm_id is not None else "-"
                    recording = " | REC" if recorder.active else ""
                    view.draw(f"{world.mode} | FSM {fsm} | {world.truth['terrain']} | {state} | {world.data.time:.2f} s{recording}")
                    next_frame = now + 1 / 30
                deadline = min(next_tick, next_frame) if view is not None else next_tick
                for event, _ in events.select(max(0, deadline - time.monotonic())):
                    peer = event.fileobj
                    if peer is listener:
                        conn, _ = listener.accept()
                        conn.setblocking(False)
                        events.register(conn, selectors.EVENT_READ, bytearray())
                        continue
                    try:
                        chunk = peer.recv(4096)
                        if chunk:
                            event.data.extend(chunk)
                            if len(event.data) > 8192:
                                raise ValueError("Command too long")
                            if b"\n" not in event.data:
                                continue
                            request = json.loads(event.data)
                            received_ns = time.monotonic_ns()
                            if recorder.active and isinstance(request, dict) and request.get("command") not in ("health", "status"):
                                recorder.sample(world)
                            try:
                                result = dispatch(world, recorder, request)
                            except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
                                if recorder.active and isinstance(request, dict):
                                    recorder.event(request, None, world, error=str(exc), received_ns=received_ns)
                                raise
                            if recorder.active:
                                recorder.event(request, result, world, received_ns=received_ns)
                            reply = {"ok": True, "result": result}
                            running = request["command"] != "shutdown"
                        else:
                            reply = None
                    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
                        reply = {"ok": False, "error": str(exc)}
                    try:
                        if reply is not None:
                            peer.settimeout(.1)
                            peer.sendall(json.dumps(reply, allow_nan=False).encode() + b"\n")
                    except (OSError, ValueError):
                        pass
                    finally:
                        events.unregister(peer)
                        peer.close()
                    if not running:
                        break
            return "viewer_closed" if running else "shutdown"
        finally:
            for event in list(events.get_map().values()):
                if event.fileobj is not listener:
                    event.fileobj.close()


def serve(path, headless):
    from .world import World
    from .viewer import SessionViewer
    from .recording import Recorder

    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path.unlink(missing_ok=True)
        try:
            world = World()
            recorder = Recorder(Path(os.environ.get("G1_SIM_RUNS_DIR", "/workspace/runs")))
            with (nullcontext() if headless else SessionViewer()) as view, socket.socket(socket.AF_UNIX) as listener:
                listener.bind(str(path))
                path.chmod(0o600)
                listener.listen(16)
                reason = "session_error"
                try:
                    reason = command_loop(world, view, listener, recorder)
                finally:
                    if recorder.active:
                        recorder.stop(world, reason=reason)
                    print(f"Session ended: {reason}", flush=True)
        finally:
            path.unlink(missing_ok=True)


def start(path, headless):
    with path.with_suffix(".start.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        client = SimClient(path, timeout=15)
        try:
            client.status()
            return
        except SimError:
            pass
        log = path.with_suffix(".log")
        cmd = [sys.executable, "-X", "faulthandler", "-m", "simulation.session.server", "serve"]
        if headless:
            cmd.append("--headless")
        with log.open("w") as output:
            process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                                       start_new_session=True)
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline and process.poll() is None:
            if path.exists():
                try:
                    client.status()
                    return
                except SimError:
                    pass
            time.sleep(.1)
        if process.poll() is None:
            process.terminate()
        raise RuntimeError(f"Could not start the simulator. {log}\n" + log.read_text()[-2000:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "serve", "shutdown"))
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    path = socket_path()
    try:
        if args.action == "shutdown":
            SimClient(path).request("shutdown")
        else:
            path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            if args.action == "start":
                start(path, args.headless)
            else:
                serve(path, args.headless)
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"g1 sim: {exc}\n")


if __name__ == "__main__":
    main()
