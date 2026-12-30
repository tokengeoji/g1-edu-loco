"""CLI for native uint16 depth capture and replay."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from g1stairs.session import create_part, dump_line, read_json, read_jsonl, run_path, write_json

from . import inspection, keepalive, publish, realsense, ros_depth


def _metadata(source, clock):
    return {
        "source": source,
        "clock_domain": clock,
        "encoding": "Z16",
        "dtype": "uint16",
        "invalid_depth_code": 0,
        "frame_id": "camera_depth_optical",
    }


def _point_to_frame(path, handle, index, image, sample):
    relative_file = f"frames/{index:06d}.npy"
    np.save(path / relative_file, image, allow_pickle=False)
    dump_line(handle, dict(sample, file=relative_file))


def _record(args):
    calibration = read_json(args.calibration) if args.calibration else None
    ros_stream = args.command == "record-ros"
    metadata = _metadata("realsense_ros2" if ros_stream else "realsense", "host_monotonic_ns")
    if ros_stream and getattr(args, "simulated_ros", False):
        metadata["source"] = "mujoco_ros2"
        if (args.depth_topic == f"{publish.CAMERA_ROOT}/depth/{publish.IMAGE_NAMES['depth']}"
                and args.depth_scale_m != 0.001):
            raise ValueError("the MuJoCo head depth publisher uses 0.001 m per 16UC1 unit")
    with create_part(args.runs_dir, args.run, "depth", metadata) as path:
        if calibration is not None:
            write_json(path / "calibration.json", calibration)
        (path / "frames").mkdir()
        index = 0
        with (path / "frames.jsonl").open("w", encoding="utf-8") as handle:
            def write_frame(image, sample):
                nonlocal index
                _point_to_frame(path, handle, index, image, sample)
                index += 1

            if ros_stream:
                ros_depth.record(args, write_frame, metadata)
            else:
                realsense.record(args.seconds, args.width, args.height, args.fps, args.device_index,
                                 write_frame, metadata)
        metadata["frame_count"] = index
    return _replay(args)


def _recorded_frames(path):
    for sample in read_jsonl(path / "frames.jsonl"):
        relative = Path(sample["file"])
        if (len(relative.parts) != 2 or relative.parts[0] != "frames" or
                relative.suffix != ".npy"):
            raise ValueError(f"invalid frame path: {relative}")
        frame_path = path / relative
        if frame_path.resolve().parent != (path / "frames").resolve():
            raise ValueError(f"frame path leaves the session frame directory: {relative}")
        yield sample, np.load(frame_path, allow_pickle=False)


def _replay(args):
    path = run_path(args.runs_dir, args.run) / "depth"
    metadata = read_json(path / "manifest.json")
    intrinsics = metadata["intrinsics"]
    expected_shape = (intrinsics["height"], intrinsics["width"])
    scale = metadata["depth_scale_m"]
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("manifest depth_scale_m must be positive and finite")
    first_host_ns = previous_host_ns = previous_number = None
    minimum = maximum = None
    invalid = pixels = skipped = discontinuities = count = 0
    for sample, image in _recorded_frames(path):
        if image.dtype != np.uint16 or image.shape != expected_shape:
            raise ValueError(f"invalid shape or dtype in {sample['file']}")
        number = sample["frame_number"]
        host_ns = sample["host_rx_monotonic_ns"]
        if previous_number is not None:
            if number > previous_number:
                skipped += number - previous_number - 1
            else:
                discontinuities += 1
            if host_ns < previous_host_ns:
                raise ValueError("host receive timestamps are out of order")
        else:
            first_host_ns = host_ns
        previous_number, previous_host_ns = number, host_ns
        valid = image[image != metadata["invalid_depth_code"]]
        if valid.size:
            frame_min, frame_max = int(valid.min()), int(valid.max())
            minimum = frame_min if minimum is None else min(minimum, frame_min)
            maximum = frame_max if maximum is None else max(maximum, frame_max)
        pixels += image.size
        invalid += image.size - valid.size
        count += 1
    if not count or count != metadata["frame_count"]:
        raise ValueError("recording frame count is empty or inconsistent with its manifest")
    device_sequence = metadata.get("frame_number_source") != "recorder_sequence"
    elapsed = (previous_host_ns - first_host_ns) / 1e9
    return {
        "part": str(path),
        "source": metadata["source"],
        "camera_model": metadata.get("model"),
        "encoding": metadata.get("encoding"),
        "frame_count": count,
        "clock_domain": metadata["clock_domain"],
        "width": intrinsics["width"],
        "height": intrinsics["height"],
        "depth_scale_m": scale,
        "elapsed_s": elapsed,
        "observed_fps": (count - 1) / elapsed if elapsed > 0 else None,
        "frame_number_gap_total": skipped if device_sequence else None,
        "nonincreasing_frame_numbers": discontinuities if device_sequence else None,
        "invalid_depth_fraction": invalid / pixels,
        "min_depth_m": None if minimum is None else minimum * scale,
        "max_depth_m": None if maximum is None else maximum * scale,
        "empty_polls": metadata.get("empty_polls", 0) if device_sequence else None,
        "calibration_available": metadata.get("calibration_scope") == "per_frame" or (path / "calibration.json").is_file(),
    }


def _int_at_least(minimum):
    def parse(raw):
        value = int(raw)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return value
    return parse


def _positive(raw):
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return value


def main(argv=None, *, simulated_ros=False):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["remote"]:
        from . import remote
        return remote.main(argv[1:])
    parser = argparse.ArgumentParser(prog="g1 camera", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("remote", help="stream ROS camera images over an SSH tunnel or view them on a development PC")
    commands.add_parser("keep-alive", help="keep the D435i open and retry after stream interruptions")
    commands.add_parser("setup", help="start the D435i once, or check the running camera")
    status = commands.add_parser("status", help="check fresh color and depth from the container camera service")
    status.add_argument("--wait", type=_positive, default=0, metavar="SECONDS",
                        help="wait for at least 30 valid frames from each stream")
    start = commands.add_parser("start", help="start the stock USB D435i and publish live ROS images and CameraInfo")
    start.add_argument("--stream", choices=("both", "color", "depth"), default="both")
    start.add_argument("--color-backend", choices=("cpu", "cuda"),
                       default=os.environ.get("G1_CAMERA_COLOR_BACKEND", "cpu"),
                       help="YUYV to BGR8 conversion. Default is G1_CAMERA_COLOR_BACKEND or cpu")
    start.add_argument("--timeout-s", type=_positive, default=5.0,
                       help="stop with a diagnostic if a selected stream sends no fresh frames")
    start.set_defaults(action=publish.start)
    probe = commands.add_parser("probe", help="check for the G1's D435i and list its Z16 profiles")
    record = commands.add_parser("record", help="record D435i depth; G1 guide default: 640x480 at 60 Hz Z16")
    ros_record = commands.add_parser("record-ros", help="subscribe to existing D435i Depth and CameraInfo")
    discover = commands.add_parser("discover", help="inspect live ROS images and enumerate DDS publication topic/type pairs")
    tty_dds = commands.add_parser("tty-dds", help="read an advertised DDS writer and print sample metadata")
    tty_usb = commands.add_parser("tty-usb", help="open a selected D435i directly and print bounded Z16 frame statistics")
    check = commands.add_parser("check", help="check live ROS images, Unitree front video payloads and D435i depth")
    check.add_argument("--depth-preview", type=Path, metavar="NEW_FILE.png",
                       help="save the first USB frame with valid depth as a grayscale PNG preview")
    check.set_defaults(action=inspection.check)
    for command in (discover, tty_dds, tty_usb, check):
        command.add_argument("--seconds", type=_positive, default=5.0)
    tty_dds.add_argument("--topic", required=True, help="exact DDS writer topic from discover")
    tty_dds.add_argument("--type", required=True, help="exact advertised DDS type name from discover")
    tty_dds.add_argument("--idl-class", help="installed publisher IDL Python class as MODULE:CLASS, if needed")
    discover.set_defaults(action=lambda args: inspection.discover(args.seconds))
    tty_dds.set_defaults(action=inspection.tty_dds)
    tty_usb.set_defaults(action=inspection.tty_usb)
    replay = commands.add_parser("replay", help="validate and summarize every stored frame")
    for command in (probe, record, ros_record, replay):
        command.add_argument("--runs-dir", type=Path, default=Path("runs"))
        if command is not probe:
            command.add_argument("--run", required=True)
    for command in (probe, record):
        command.add_argument("--source", choices=("realsense",), default="realsense")
    width, height, fps = realsense.G1_DEPTH_PROFILE
    for command in (start, record, tty_usb, check):
        command.add_argument("--device-index", type=_int_at_least(0))
        command.add_argument("--width", type=_int_at_least(1), default=width)
        command.add_argument("--height", type=_int_at_least(1), default=height)
        command.add_argument("--fps", type=_int_at_least(1), default=30 if command is start else fps)
    for command in (record, ros_record):
        command.add_argument("--seconds", type=_positive, default=10.0)
        command.add_argument("--calibration", type=Path)
    ros_record.add_argument("--depth-topic", required=True)
    ros_record.add_argument("--info-topic", required=True)
    ros_record.add_argument("--depth-scale-m", type=_positive, required=True,
                            help="verified metres per stored pixel unit of this publisher")
    ros_record.add_argument("--timeout-s", type=_positive, default=5.0,
                            help="seconds to wait for the first exact Image/CameraInfo pair")
    probe.set_defaults(action=lambda _: realsense.probe())
    record.set_defaults(action=_record)
    ros_record.set_defaults(action=_record)
    replay.set_defaults(action=_replay)
    args = parser.parse_args(argv)
    args.simulated_ros = simulated_ros
    try:
        if args.command == "setup":
            return keepalive.setup()
        if args.command == "keep-alive":
            keepalive.run()
            return 0
        if args.command == "status" or (args.command == "start" and keepalive.active()):
            return keepalive.check(getattr(args, "wait", 0))
        result = args.action(args)
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if args.command == "check":
            usb = result["usb_depth"]
            if args.depth_preview is not None and "depth_preview" not in usb:
                return 1
            if not (result["ros"].get("status") == "ROS_IMAGE_RECEIVED"
                    or result["front_video_dds"].get("samples_with_video_bytes")
                    or usb.get("frames_with_valid_depth")):
                return 1
    except ImportError as exc:
        print(json.dumps({"status": "DEPENDENCY_MISSING", "detail": str(exc)}), file=sys.stderr)
        return 1
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        if isinstance(exc, realsense.CameraError):
            status, _, detail = str(exc).partition(": ")
        else:
            status, detail = "DEPTH_COMMAND_FAILED", str(exc)
        print(json.dumps({"status": status, "detail": detail}, ensure_ascii=False), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("카메라 작업을 중단했습니다.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
