# Author: Codex (IIC)
"""PC2 operator commands backed by sensors on the isolated MuJoCo robot."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from g1stairs.camera.__main__ import _point_to_frame, _replay
from g1stairs.geometry.projection import Calibration, camera_rays, deproject
from g1stairs.geometry.surfaces import MeasurementOptions, measure_surfaces
from g1stairs.geometry.terminal import format_stairs
from g1stairs.geometry.terminal_map import format_stair_map
from g1stairs.monitoring.__main__ import positive
from g1stairs.session import create_part, read_json, write_json


def depth_frames(seconds):
    from g1_walk import client
    from sensor_module import CAMERA_RATE_HZ, request

    pose = client("pose")
    model, generation = pose["model"], pose["generation"]
    last_stamp = -1
    last_sequence = -1
    deadline = None
    while deadline is None or time.monotonic() < deadline:
        active = client("pose")
        if active["model"] != model or active["generation"] != generation:
            raise ValueError("시뮬레이터가 재시작되거나 초기화되어 기록을 중단했습니다.")
        frame, arrays = request("camera", model, b"F", generation=generation)
        if "depth_m" not in arrays:
            raise ValueError("깊이 스트림을 켜세요: g1 camera start --stream depth")
        sequence, stamp = frame["sequence"], frame["stamp_ns"]
        if sequence < last_sequence or stamp < last_stamp or (stamp > last_stamp and sequence == last_sequence):
            raise ValueError("시뮬레이션 시각 또는 카메라 프레임 번호가 초기화되었습니다.")
        if stamp > last_stamp:
            last_stamp, last_sequence = stamp, sequence
            if deadline is None:
                deadline = time.monotonic() + seconds
            info = frame["camera"]
            intrinsics = dict(width=info["size_px"][0], height=info["size_px"][1],
                              fx=info["fx_px"], fy=info["fy_px"], cx=info["cx_px"], cy=info["cy_px"],
                              distortion="none", coefficients=[0.] * 5)
            pose = dict(source_frame=info["frame"], frame_id="world", rotation=info["rotation_to_world"],
                        translation_m=info["translation_world_m"],
                        ground_z_m=0.0 if frame.get("terrain") in ("stairs", "flat", "ramp") else None)
            depth = arrays["depth_m"]
            mm = np.where(np.isfinite(depth) & (depth > 0) & (depth <= 65.535),
                          np.rint(depth * 1000), 0).astype(np.uint16)
            sample = dict(frame_number=frame["sequence"], sim_time_s=frame["sim_time_s"],
                          sim_stamp_ns=frame["stamp_ns"], host_rx_monotonic_ns=time.monotonic_ns(),
                          calibration=pose)
            yield info, intrinsics, sample, mm
        time.sleep(min(0.5 / CAMERA_RATE_HZ, max(0, deadline - time.monotonic())))


def record(args):
    metadata = dict(source="mujoco", clock_domain="host_monotonic_ns", encoding="Z16",
                    dtype="uint16", invalid_depth_code=0, depth_scale_m=.001,
                    frame_number_source="sim_sensor_sequence", duration_requested_s=args.seconds,
                    calibration_scope="fixed_pose_per_run" if args.calibration else "per_frame")
    with create_part(args.runs_dir, args.run, "depth", metadata) as path:
        if args.calibration:
            write_json(path / "calibration.json", read_json(args.calibration))
        (path / "frames").mkdir()
        with (path / "frames.jsonl").open("w", encoding="utf-8") as out:
            for index, (camera, intrinsics, sample, depth) in enumerate(depth_frames(args.seconds)):
                if index == 0:
                    metadata.update(intrinsics=intrinsics, frame_id=camera["frame"], model=camera["model"])
                if metadata["intrinsics"] != intrinsics or metadata["frame_id"] != camera["frame"]:
                    raise ValueError("깊이 카메라의 보정값 또는 광학 좌표계가 바뀌었습니다.")
                _point_to_frame(path, out, index, depth, sample)
                metadata["frame_count"] = index + 1
    print(json.dumps(_replay(args), ensure_ascii=False, allow_nan=False, indent=2))


def live(args):
    from g1stairs.geometry.projection import load_calibration

    due_ns = 0
    rays = None
    for camera, intrinsics, sample, depth in depth_frames(args.seconds):
        received = sample["host_rx_monotonic_ns"]
        if received < due_ns:
            continue
        if rays is None:
            rays = camera_rays(intrinsics, simulated=True)
        pose = (load_calibration(args.calibration, camera["frame"])[0] if args.calibration
                else Calibration.from_mapping(sample["calibration"]))
        points = deproject(depth, rays, .001, pose)
        result = measure_surfaces(points, pose.translation_m, pose.ground_z_m,
                                  MeasurementOptions(args.grid_m, args.height_tolerance_m, args.min_samples))
        result.update(frame_number=sample["frame_number"], frame_id=pose.frame_id)
        print(format_stairs(result), flush=True)
        if args.map:
            print(format_stair_map(result), flush=True)
        due_ns = received + int(args.interval * 1e9)


def health(args):
    from g1stairs.monitoring.telemetry import Receiver, serialize, subscribe
    from g1stairs.monitoring.__main__ import wait_for_first
    from simulation.monitoring.health import format_health

    if not args.cold_danger < args.cold_warn < args.warn < args.danger:
        raise ValueError("expected cold_danger < cold_warn < warn < danger")
    receiver = Receiver(capacity=1)
    with subscribe("lo", 0, receiver):
        while True:
            received, message = wait_for_first(receiver, 5)
            print(format_health(serialize(message, received, simulated=True), "mujoco"), flush=True)
            time.sleep(1)
            receiver.wait(0)  # Discard the previous reporting interval's queued sample.


def main(argv):
    if argv[:1] == ["monitor"]:
        from g1stairs.monitoring.__main__ import main as monitor
        return monitor(argv[1:], simulated=True)
    if argv[:2] == ["camera", "record-ros"]:
        from g1stairs.camera.__main__ import main as camera
        return camera(argv[1:], simulated_ros=True)
    if argv[:1] == ["health"]:
        parser = argparse.ArgumentParser(prog="g1 health", description="시뮬레이션 관절 상태 · 온도와 BMS는 미제공")
        parser.add_argument("nic", nargs="?", default="lo", choices=("lo", "eth0"))
        for name, default in (("warn", 70), ("danger", 80), ("cold_warn", 10), ("cold_danger", 5)):
            parser.add_argument(name, nargs="?", type=int, default=default)
        health(parser.parse_args(argv[1:]))
    elif argv[:2] == ["camera", "record"]:
        parser = argparse.ArgumentParser(prog="g1 camera record", description="켜 둔 시뮬레이션 카메라에서 깊이·프레임별 자세를 기록")
        parser.add_argument("--run", required=True)
        parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
        parser.add_argument("--seconds", type=positive, default=10.)
        parser.add_argument("--calibration", type=Path, help="보관할 별도 고정 자세 보정값")
        record(parser.parse_args(argv[2:]))
    elif argv[:2] == ["stairs", "live"]:
        from g1stairs.geometry import live as pc2_live
        from g1stairs.geometry.__main__ import add_surface_options
        parser = argparse.ArgumentParser(prog="g1 stairs live", description="켜 둔 카메라의 깊이로 계단 치수 표시")
        pc2_live.configure_parser(parser, simulated=True)
        add_surface_options(parser)
        args = parser.parse_args(argv[2:])
        if args.source == "ros":
            pc2_live.run(args, simulated=True)
        else:
            if any(v is not None for v in (args.depth_topic, args.info_topic, args.depth_scale_m, args.timeout_s)):
                parser.error("ROS 토픽 옵션에는 --source ros를 사용하세요")
            if not all(np.isfinite(v) and v > 0 for v in (args.seconds, args.interval)):
                parser.error("--seconds and --interval must be positive and finite")
            live(args)
    else:
        raise ValueError("unknown operator command")


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        sys.exit(f"g1: {error}")
