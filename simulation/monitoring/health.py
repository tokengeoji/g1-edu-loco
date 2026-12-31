# Author: Codex (IIC)
"""Watch MuJoCo joint activity or read temperatures from a saved Unitree session."""

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

from g1_recording.session import read_json, read_jsonl


class Latest:
    """Follow complete records while the simulation appends to its JSONL file."""

    def __init__(self, run_dir):
        self.path = run_dir / "state"
        self.offset = 0
        self.latest = None
        self.lock = threading.Lock()

    def sample(self, index=0):
        with self.lock:
            try:
                manifest = read_json(self.path / "manifest.json")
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


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def temperature_value(value):
    value = float(value)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("expected a finite temperature in °C")
    return value


def format_health(sample, source):
    """Format one sample using its recording provenance and the available sensors."""
    if sample.get("source", source) != source:
        raise ValueError("Sample source differs from the recording manifest")
    joints = sample["joints"]
    if source in ("mujoco", "isaacgym"):
        fields = [f"모의 t={sample['sim_time_s']:.3f} s", f"관절 {len(joints)}개"]
        for key, label, unit in (("dq_rad_s", "최대 |관절 각속도|", "rad/s"),
                                 ("sim_actuator_torque_nm", "최대 |구동 토크|", "N·m")):
            peak = max((j for j in joints if finite(j.get(key))), key=lambda j: abs(j[key]), default=None)
            if peak is not None:
                fields.append(f"{label} {abs(peak[key]):.3f} {unit} ({peak['name']})")
        fields.append("모터·IMU 온도 / BMS / 전압 미제공")
        return " · ".join(fields)
    if source != "unitree":
        raise ValueError("Expected a MuJoCo or Unitree state manifest")

    from simulation.monitoring.thermal import motor_level

    # PC2 state logs contain LowState motor and IMU fields. The original health
    # monitor receives BMS separately, and the state recorder does not save it.
    lines = ["PC2 실측 기록 · 모터\ttemp0 °C\ttemp1 °C\t실험실 온도 경보"]
    for joint in joints:
        casing = joint.get("temperature_casing_c")
        winding = joint.get("temperature_winding_c")
        casing = casing if finite(casing) else None
        winding = winding if finite(winding) else None
        level = "미제공"
        if casing is not None or winding is not None:
            level = motor_level(casing, winding)
            if casing is None or winding is None:
                level += " (부분 측정)"
        name = joint.get("name") or f"motor_{joint['index']}"
        lines.append(f"{name}\t{casing if casing is not None else '—'}\t"
                     f"{winding if winding is not None else '—'}\t{level}")
    imu = (sample.get("imu") or {}).get("temperature_c")
    lines.append(f"IMU 온도 {str(imu) + ' °C' if finite(imu) else '미제공'} · BMS / 모터 전압 기록 미제공")
    return "\n".join(lines)


def terminal(source):
    print("MuJoCo 상태 기록 대기 · Ctrl+C 종료", flush=True)
    previous = None
    while True:
        info = source.sample()
        sample = info["sample"]
        if sample and sample["sim_time_s"] != previous:
            print(format_health(sample, "mujoco"), flush=True)
            previous = sample["sim_time_s"]
        if info["status"] == "finished":
            print("상태 기록 종료", flush=True)
            return
        time.sleep(0.2)


def replay(run_dir):
    state = run_dir / "state"
    manifest = read_json(state / "manifest.json")
    if manifest.get("source") != "unitree" or not manifest.get("complete"):
        raise ValueError("Temperature replay requires a completed Unitree PC2 state recording")
    previous = None
    seen = False
    for sample in read_jsonl(state / "samples.jsonl"):
        # Current recorders hold the same temperatures for ten seconds. Older
        # logs without a temperature timestamp have a separate reading per row.
        stamp = sample.get("temperature_host_rx_monotonic_ns")
        if seen and stamp is not None and stamp == previous:
            continue
        if stamp is not None:
            print(f"온도 표본 수신 시각 {stamp} ns (PC2 단조 시계)")
        print(format_health(sample, "unitree"), flush=True)
        previous = stamp
        seen = True
    if not seen:
        raise ValueError("Unitree recording has no state samples")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-dir", type=Path, metavar="RUN", help="follow the simulation run containing state/")
    mode.add_argument("--replay", type=Path, metavar="PC2_RUN", help="read recorded Unitree motor and IMU temperatures")
    mode.add_argument("--check-temperature", nargs=2, type=temperature_value, metavar=("TEMP0", "TEMP1"),
                      help="check the lab motor alert using two manually supplied temperatures in °C")
    args = parser.parse_args(argv)
    try:
        if args.check_temperature is not None:
            from simulation.monitoring.thermal import motor_level

            casing, winding = args.check_temperature
            print(f"수동 시험 입력 · temp0 {casing:g} °C · temp1 {winding:g} °C · "
                  f"실험실 온도 경보 {motor_level(casing, winding)}")
        elif args.replay is not None:
            replay(args.replay)
        else:
            terminal(Latest(args.run_dir))
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as err:
        print(f"simulation health: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
