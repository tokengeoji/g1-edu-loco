# Author: Codex (IIC)
"""Record a repeatable no-input, forward-command and stopped trial on level ground."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

from simulation.session.client import SimClient


def phase(sim, name, duration, target):
    start = sim.status()
    deadline = time.monotonic() + duration * 5 + 5
    end = start
    while end["sim_time_s"] - start["sim_time_s"] < duration:
        if end.get("outcome") or end["paused"] or time.monotonic() >= deadline:
            raise RuntimeError(f"{name} interrupted: {end}")
        if target:
            sim.move(target)
        time.sleep(.08)
        end = sim.status()
    dx, dy = (end["base_position_m"][axis] - start["base_position_m"][axis] for axis in (0, 1))
    result = {"phase": name, "start_sim_s": start["sim_time_s"], "end_sim_s": end["sim_time_s"],
              "target_vx_m_s": target, "world_dx_m": dx, "world_dy_m": dy,
              "horizontal_displacement_m": math.hypot(dx, dy)}
    print(f"{name:15s}  dx={dx:+.4f} m  dy={dy:+.4f} m", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--idle", choices=("stand", "policy"), default="stand")
    parser.add_argument("--fsm", type=int, choices=(501, 500, 802), default=501,
                        help="501 walks, 802 holds position, and 500 leaves the current FSM unchanged")
    args = parser.parse_args()
    name = datetime.now(timezone.utc).strftime(f"stand-walk-{args.fsm}-{args.idle}-%Y%m%dT%H%M%S%fZ")
    sim = SimClient()
    if sim.request("record", action="status")["active"]:
        parser.exit(1, "현재 기록을 종료한 뒤 새 시험을 시작하세요.\n")
    sim.terrain("flat")
    sim.idle("stand")  # Both conditions start from the same physically settled stance.
    sim.mode("walk")
    sim.pause()
    sim.key({500: "v", 501: "8", 802: "2"}[args.fsm])
    sim.key("\r")
    observed = sim.fsm()
    if observed != args.fsm:
        parser.exit(1, f"요청 FSM={args.fsm}, 현재 FSM={observed}. 전진 시험을 시작하지 않았습니다.\n")
    sim.idle(args.idle)
    sim.start_recording(name)
    report = {"fsm": args.fsm, "idle": args.idle, "phases": [], "completed": False}
    try:
        sim.resume()
        for phase_name, seconds, target in (("idle", 5, 0.), ("forward", 3, .20), ("stopped", 5, 0.)):
            if phase_name == "stopped":
                sim.stop()
            report["phases"].append(phase(sim, phase_name, seconds, target))
        report["completed"] = True
    finally:
        try:
            sim.stop()
        finally:
            sim.stop_recording()
            path = Path("/workspace/runs") / name / "trial.json"
            path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(path, flush=True)


if __name__ == "__main__":
    main()
