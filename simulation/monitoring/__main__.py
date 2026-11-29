# Author: Codex (IIC)
"""Observe a local walking simulation without opening a DDS participant."""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

from g1stairs.monitoring.dashboard import Recording, serve


class Latest:
    """Read the last complete JSONL record, including during a concurrent append."""

    def __init__(self, run_dir):
        self.path = run_dir / "state"
        self.offset = 0
        self.latest = None
        self.lock = threading.Lock()

    def sample(self, index=0):
        with self.lock:
            try:
                manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                return {"source": "mujoco", "status": "waiting", "sample": None}
            if manifest["source"] != "mujoco":
                raise ValueError("Expected a MuJoCo simulation run")
            with (self.path / "samples.jsonl").open("rb") as stream:
                stream.seek(self.offset)
                latest_line = None
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    latest_line = line
                    self.offset = stream.tell()
                if latest_line:
                    self.latest = json.loads(latest_line)
            status = "finished" if manifest["complete"] else "live" if self.latest else "waiting"
            return {"source": "mujoco", "status": status, "sample": self.latest}


def terminal(source):
    print("MuJoCo · 모터/IMU 온도, BMS, 모터 전압: 미제공", flush=True)
    print("상태 기록 대기 · 종료 Ctrl+C", flush=True)
    previous = None
    while True:
        info = source.sample()
        sample = info["sample"]
        if sample and sample["sim_time_s"] != previous:
            sim_time = sample["sim_time_s"]
            speeds = [abs(j["dq_rad_s"]) for j in sample["joints"]]
            print(f"t={sim_time:.3f} s · 관절 {len(speeds)}개 · 최대 |dq| {max(speeds):.3f} rad/s",
                  flush=True)
            previous = sim_time
        if info["status"] == "finished":
            print("상태 기록 종료", flush=True)
            return
        time.sleep(0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="walk run directory containing state/")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tty", action="store_true", help="watch joint activity in the terminal")
    mode.add_argument("--replay", action="store_true", help="browse saved samples in the dashboard")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        if args.replay:
            source = Recording(args.run_dir / "state")
            if source.metadata["source"] != "mujoco" or not source.metadata["complete"]:
                raise ValueError("Replay requires a completed MuJoCo recording")
        else:
            source = Latest(args.run_dir)
        if args.tty:
            terminal(source)
        else:
            serve(source, "127.0.0.1", args.port)
    except KeyboardInterrupt:
        return 0
    except (OSError, KeyError, ValueError) as err:
        print(f"simulation monitor: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
