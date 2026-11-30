# Author: Codex (IIC)
"""View and inspect metric G1 depth images from a desktop on the robot network."""
import argparse
from collections import deque
import ipaddress
import json
import os
import threading
import time

import numpy as np

HEAD_TOPIC = "/g1/head/depth/image_rect_raw"
PROJECT_TOPICS = {HEAD_TOPIC, "/g1_remote/depth/image_rect_raw"}


def metric_depth(msg, uint16_scale):
    enc = msg.encoding.upper()
    if enc not in ("16UC1", "32FC1"):
        raise ValueError(f"Expected 16UC1 or 32FC1 depth, received {msg.encoding}")
    if enc == "16UC1" and uint16_scale is None:
        raise ValueError("Unknown depth units. Supply --u16-scale in metres per unit.")
    dtype = np.dtype((">" if msg.is_bigendian else "<") + ("u2" if enc == "16UC1" else "f4"))
    raw = msg.data
    try:
        buf = memoryview(raw).cast("B")
    except TypeError:
        buf = memoryview(bytes(raw))
    if (msg.width <= 0 or msg.height <= 0 or msg.step < msg.width * dtype.itemsize
            or len(buf) != msg.step * msg.height):
        raise ValueError("Invalid image dimensions, row stride or payload size")
    depth = np.ndarray((msg.height, msg.width), dtype=dtype, buffer=buf,
                       strides=(msg.step, dtype.itemsize)).astype(np.float32)
    if enc == "16UC1":
        depth *= uint16_scale
    valid = np.isfinite(depth)
    valid[valid] = depth[valid] > 0
    depth[~valid] = np.nan
    return depth


def summarize(msg, scale):
    depth = metric_depth(msg, scale)
    height, width = depth.shape
    # Use a 5x5 centre patch (clipped to the frame at small resolutions).
    y, x = height // 2, width // 2
    patch = depth[max(0, y-2):y+3, max(0, x-2):x+3]
    patch = patch[np.isfinite(patch)]
    valid = depth[np.isfinite(depth)]
    p10, p50, p90 = np.percentile(valid, (10, 50, 90)) if valid.size else (None,) * 3
    stamp = msg.header.stamp
    return dict(depth=depth, encoding=msg.encoding, frame_id=msg.header.frame_id,
                stamp=f"{stamp.sec}.{stamp.nanosec:09d}", valid_count=int(valid.size),
                center=float(np.median(patch)) if patch.size else None,
                p10=p10, p50=p50, p90=p90)


class Monitor:
    def __init__(self, topic, scale):
        self.scale = scale
        self.lock = threading.Lock()
        self.arrivals = deque(maxlen=60)
        self.state = dict(topic=topic, source="", status="Waiting for depth", received=None, count=0)

    def status(self, source, message):
        print(f"{source}: {message}", flush=True)
        with self.lock:
            if self.state["received"] is None or self.state["source"] == source:
                self.state = dict(self.state, status=message)

    def accept(self, source, msg):
        now = time.monotonic()
        with self.lock:
            if (source == "DDS" and self.state["source"] == "ROS 2"
                    and now - self.state["received"] < 2):
                return
        try:
            values = summarize(msg, self.scale)
        except (ValueError, TypeError, AttributeError) as exc:
            with self.lock:
                repeated = self.state["status"] == str(exc)
            if not repeated:
                self.status(source, str(exc))
            return
        with self.lock:
            if (source != self.state["source"] or not self.arrivals or
                    now - self.arrivals[-1] > 2):
                self.arrivals.clear()
            self.arrivals.append(now)
            span = now - self.arrivals[0]
            self.state = dict(self.state, **values, received=now, source=source,
                              count=self.state["count"] + 1, status="Receiving depth images",
                              hz=(len(self.arrivals)-1)/span if span > 0 else None)

    def snapshot(self):
        with self.lock:
            return self.state.copy()


def run_ros(topic, on_image, status, stop):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    rclpy.init(args=[])
    node = rclpy.create_node("g1_external_depth_monitor")
    try:
        sub = node.create_subscription(Image, topic, on_image, qos_profile_sensor_data)
        status(f"Waiting for Image on {topic}")
        while not stop.is_set() and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

def foxy_dds_image_type():
    """CDR layout from Foxy builtin_interfaces/Time, std_msgs/Header and sensor_msgs/Image."""
    from dataclasses import dataclass
    from cyclonedds.idl import IdlStruct
    from cyclonedds.idl.annotations import final
    from cyclonedds.idl.types import int32, uint32, uint8, sequence

    @dataclass
    @final
    class Time_(IdlStruct, typename="builtin_interfaces.msg.dds_.Time_"):
        sec: int32
        nanosec: uint32

    @dataclass
    @final
    class Header_(IdlStruct, typename="std_msgs.msg.dds_.Header_"):
        stamp: Time_
        frame_id: str

    @dataclass
    @final
    class Image_(IdlStruct, typename="sensor_msgs.msg.dds_.Image_"):
        header: Header_
        height: uint32
        width: uint32
        encoding: str
        is_bigendian: uint8
        step: uint32
        data: sequence[uint8]

    return Image_


def run_dds(topic, domain, on_image, status, stop):
    """Receive sensor_msgs/Image directly from the ROS-mapped DDS topic."""
    import time
    try:
        from cyclonedds.builtin import BuiltinDataReader, BuiltinTopicDcpsPublication
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.dynamic import get_types_for_typeid
        from cyclonedds.qos import Policy, Qos
        from cyclonedds.sub import DataReader, Subscriber
        from cyclonedds.topic import Topic
        from cyclonedds.util import duration
    except (ImportError, OSError) as exc:
        status(f"Cyclone DDS is unavailable: {exc}")
        return

    dds_name = "rt/" + topic.lstrip("/")
    image_type = "sensor_msgs::msg::dds_::Image_"
    last_status = None

    def report(message):
        nonlocal last_status
        if message != last_status:
            status(message)
            last_status = message

    while not stop.is_set():
        try:
            participant = DomainParticipant(domain)
            discovery = BuiltinDataReader(participant, BuiltinTopicDcpsPublication)
            report(f"Waiting for DDS Image writer on {dds_name} (domain {domain})")
            writer = None
            while writer is None and not stop.is_set():
                for endpoint in discovery.take(512):
                    if not endpoint.sample_info.valid_data or endpoint.topic_name != dds_name:
                        continue
                    if endpoint.type_name != image_type:
                        report(f"{dds_name} advertises {endpoint.type_name}; expected {image_type}")
                    else:
                        writer = endpoint
                        break
                if writer is None:
                    stop.wait(0.1)
            if stop.is_set():
                return

            if writer.type_id is None:
                dtype = foxy_dds_image_type()
                report(f"{dds_name} advertises {image_type} without a type identifier; using the Foxy Image layout")
            else:
                dtype, _ = get_types_for_typeid(participant, writer.type_id, duration(seconds=3))
                if dtype.__idl__.get_type_id() != writer.type_id:
                    report(f"{dds_name} type lookup returned a different type identifier; use the ROS 2 Image subscriber")
                    stop.wait(3)
                    continue
            image_topic = Topic(participant, dds_name, dtype)
            partition = writer.qos[Policy.Partition]
            sub = Subscriber(participant, qos=Qos(partition) if partition else None)
            qos = Qos(Policy.Reliability.BestEffort, Policy.Durability.Volatile, Policy.History.KeepLast(1))
            reader = DataReader(sub, image_topic, qos=qos)
            report(f"DDS Image writer discovered on {dds_name}; waiting for samples")
            last_sample = time.monotonic()
            while not stop.is_set() and time.monotonic() - last_sample < 10:
                for image in reader.take(1):
                    if image.sample_info.valid_data:
                        on_image(image)
                        last_sample = time.monotonic()
                stop.wait(0.01)
            if not stop.is_set():
                report(f"No fresh DDS samples on {dds_name}; checking for the writer again")
            del reader, sub, image_topic
        except Exception as exc:
            report(f"DDS receiver on {dds_name}: {exc}")
            stop.wait(2)


def scene_range(depth):
    """Choose metre-based display limits; ignore invalid pixels and isolated outliers."""
    sample = depth[::2, ::2]
    valid = sample[np.isfinite(sample)]
    valid = valid[valid > 0]
    if not valid.size:
        return None
    lo, hi = np.percentile(valid, (2, 98))
    # Leave at least 20 cm across the scale so a flat wall does not amplify mm-scale noise.
    mid = (lo + hi) / 2
    half = max((hi - lo) / 2, .1)
    return max(0, np.floor((mid - half) * 20) / 20), np.ceil((mid + half) * 20) / 20


def render_panel(snapshot, now, min_m, max_m, mouse_xy=None, auto_range=False):
    """Render the 640 x 480 sensor image at native resolution; mouse_xy uses panel pixels."""
    import cv2
    import numpy as np

    panel = np.full((650, 1000, 3), (35, 30, 26), np.uint8)
    white = (241, 242, 240)
    muted = (185, 186, 180)
    amber = (98, 196, 242)
    green = (164, 220, 143)

    def text(value, x, y, scale=0.52, color=white, max_width=None):
        label = str(value)
        if max_width:
            while label and cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                           scale, 1)[0][0] > max_width:
                label = label[:-4] + "..." if len(label) > 4 else ""
        cv2.putText(panel, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    color, 1, cv2.LINE_AA)

    def metres(value):
        if value is None or not np.isfinite(value):
            return "No valid depth"
        return f"{value:.3f} m"

    received = snapshot.get("received")
    age = None if received is None else max(0.0, now - received)
    depth = snapshot.get("depth")
    live = age is not None and age <= 2 and depth is not None and depth.size > 0
    if live:
        state = "LIVE" if snapshot.get("valid_count") else "LIVE / NO VALID DEPTH"
    elif age is None:
        state = "WAITING FOR DEPTH"
    else:
        state = "STALE / NO FRESH DEPTH"

    text("Optical-axis depth (Z)", 20, 32, 0.86)
    text(state, 680, 32, 0.64, green if live and snapshot.get("valid_count") else amber)
    text(snapshot.get("topic") or "Waiting for depth topic", 20, 62, 0.55, muted, 960)
    left, top, box_w, box_h = 20, 80, 640, 480
    cv2.rectangle(panel, (left, top), (left + box_w - 1, top + box_h - 1), (0, 0, 0), -1)
    mouse_value = "Move cursor onto image"
    if live:
        height, width = depth.shape
        valid = np.isfinite(depth)
        valid[valid] = depth[valid] > 0
        index = np.zeros(depth.shape, np.uint8)
        index[valid] = ((np.clip(depth[valid], min_m, max_m) - min_m) *
                        (255.0 / (max_m - min_m))).round().astype(np.uint8)
        colors = cv2.applyColorMap(index, cv2.COLORMAP_VIRIDIS)
        colors[~valid] = 0
        factor = min(box_w / width, box_h / height)
        draw_w, draw_h = max(1, round(width * factor)), max(1, round(height * factor))
        x0, y0 = left + (box_w - draw_w) // 2, top + (box_h - draw_h) // 2
        panel[y0:y0 + draw_h, x0:x0 + draw_w] = cv2.resize(
            colors, (draw_w, draw_h), interpolation=cv2.INTER_NEAREST)
        if mouse_xy:
            mx, my = mouse_xy
            if x0 <= mx < x0 + draw_w and y0 <= my < y0 + draw_h:
                u, v = (mx - x0) * width // draw_w, (my - y0) * height // draw_h
                mouse_value = f"({u}, {v})  {metres(depth[v, u])}"
                cv2.drawMarker(panel, (mx, my), (255, 255, 255), cv2.MARKER_CROSS, 11, 1)
    else:
        text("Waiting for a fresh depth frame", left + 112, top + box_h // 2, 0.66, muted)

    ramp = np.tile(np.linspace(0, 255, box_w).astype(np.uint8), (12, 1))
    panel[576:588, left:left + box_w] = cv2.applyColorMap(ramp, cv2.COLORMAP_VIRIDIS)
    text(f"{min_m:g} m", left, 610)
    text("Auto color scale (P2-P98)" if auto_range else "Fixed color scale", 219, 610, 0.49, muted)
    right_label = f"{max_m:g} m"
    label_width = cv2.getTextSize(right_label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0][0]
    text(right_label, left + box_w - label_width, 610)
    text("Black pixels: no valid depth", left, 635, 0.46, muted)

    x = 680
    def row(label, value, y):
        text(label, x, y, 0.44, muted)
        text(value, x, y + 21, 0.54, white, 308)

    row("Source", snapshot.get("source") or "Discovering", 90)
    row("Status", snapshot.get("status") or state, 140)
    if age is not None:
        rate = snapshot.get("hz")
        hz = f"  |  {rate:.1f} Hz" if live and rate is not None and np.isfinite(rate) else ""
        row("Last received", f"{age:.1f} s ago{hz}", 190)
    if live:
        row("Depth image", f"{width} x {height}  {snapshot.get('encoding') or ''}", 240)
        n_valid = int(snapshot["valid_count"])
        row("Valid pixels / total", f"{n_valid:,} / {depth.size:,}  ({n_valid / depth.size:.1%})", 290)
        row("Center patch median Z", metres(snapshot.get("center")), 340)
        if n_valid:
            row("Frame P10 / median / P90 (m)",
                " / ".join(f"{snapshot[key]:.3f}" for key in ("p10", "p50", "p90")), 390)
        row("Cursor pixel (u, v) and Z", mouse_value, 440)
    if age is not None:
        row("Frames received / frame ID", f"{snapshot['count']}  {snapshot.get('frame_id', '')}", 493)
        text("Header stamp (s)  " + snapshot.get("stamp", ""), x, 546, 0.44, muted, 308)
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default=HEAD_TOPIC, help="absolute ROS Image topic name")
    parser.add_argument("--domain", type=int, default=int(os.environ.get("ROS_DOMAIN_ID", 0)))
    parser.add_argument("--address", type=ipaddress.IPv4Address, help="local wired IPv4 address")
    parser.add_argument("--source", choices=("auto", "ros", "dds"), default="auto")
    parser.add_argument("--u16-scale", type=float, help="metres per raw 16UC1 unit; project topics default to 0.001")
    parser.add_argument("--range", type=float, nargs=2, metavar=("NEAR_M", "FAR_M"), help="fixed colour scale in metres (default: fit to scene)")
    parser.add_argument("--terminal", action="store_true", help="print JSON readings once per second without a window")
    parser.add_argument("--save-first", metavar="PNG", help="save the first received depth panel")
    args = parser.parse_args()
    if not args.topic.startswith("/") or args.topic == "/":
        parser.error("--topic requires an absolute ROS topic name")
    if args.u16_scale is not None and (not np.isfinite(args.u16_scale) or args.u16_scale <= 0):
        parser.error("--u16-scale must be positive and finite")
    if args.range is not None and (not all(np.isfinite(args.range)) or not 0 <= args.range[0] < args.range[1]):
        parser.error("--range requires 0 <= near < far, in metres")
    if args.save_first and (os.path.exists(args.save_first) or not args.save_first.lower().endswith(".png")):
        parser.error("--save-first requires a new .png path")
    os.environ["ROS_DOMAIN_ID"] = str(args.domain)
    if args.address:
        os.environ["CYCLONEDDS_URI"] = ('<CycloneDDS><Domain><General><Interfaces>'
            f'<NetworkInterface address="{args.address}"/>'
            '</Interfaces></General></Domain></CycloneDDS>')
    if args.u16_scale is None and args.topic in PROJECT_TOPICS:
        args.u16_scale = 0.001
    if not args.terminal or args.save_first:
        import cv2
    stop = threading.Event()
    monitor = Monitor(args.topic, args.u16_scale)

    def listen(source):
        status = lambda text: monitor.status(source, text)
        callback = lambda msg: monitor.accept(source, msg)
        try:
            if source == "ROS 2":
                run_ros(args.topic, callback, status, stop)
            else:
                if args.source == "auto":
                    # Start native discovery only when ROS is missing or its images go stale.
                    if stop.wait(3):
                        return
                    while not stop.is_set():
                        received = monitor.snapshot()["received"]
                        if received is None or time.monotonic() - received > 2:
                            break
                        stop.wait(.5)
                run_dds(args.topic, args.domain, callback, status, stop)
        except Exception as exc:
            status(str(exc))

    limits = args.range or (0.2, 4.0)
    next_range_update = 0.0
    mouse = [None]
    title = "G1 depth monitor"
    if not args.terminal:
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        def on_mouse(event, x, y, flags, param):
            mouse[0] = (x, y)
        cv2.setMouseCallback(title, on_mouse)
    sources = {"auto": ("ROS 2", "DDS"), "ros": ("ROS 2",), "dds": ("DDS",)}
    threads = [threading.Thread(target=listen, args=(source,), daemon=True)
               for source in sources[args.source]]
    for thread in threads:
        thread.start()
    try:
        while True:
            snap = monitor.snapshot()
            now = time.monotonic()
            age = None if snap["received"] is None else max(0, now-snap["received"])
            live = age is not None and age <= 2
            if (not args.terminal or args.save_first) and args.range is None and live and now >= next_range_update:
                fitted = scene_range(snap["depth"])
                if fitted is not None:
                    limits = fitted
                next_range_update = now + 0.5
            if args.save_first and live:
                panel = render_panel(snap, now, *limits, auto_range=args.range is None)
                if not cv2.imwrite(args.save_first, panel):
                    raise OSError(f"Could not write {args.save_first}")
                print(f"Saved depth panel to {args.save_first}", flush=True)
                args.save_first = None
            if args.terminal:
                row = {k: snap[k] for k in ("topic", "source", "status", "count")}
                row.update(live=live, age_s=age)
                if live:
                    for k in ("encoding", "frame_id", "stamp", "valid_count", "hz"):
                        row[k] = snap[k]
                    row.update(height=snap["depth"].shape[0], width=snap["depth"].shape[1],
                               valid_fraction=snap["valid_count"]/snap["depth"].size)
                    for k in ("center", "p10", "p50", "p90"):
                        row[k + "_m"] = snap[k]
                elif age is not None:
                    row["status"] = "Stale: waiting for fresh depth"
                print(json.dumps(row, allow_nan=False), flush=True)
                time.sleep(1)
            else:
                cv2.imshow(title, render_panel(snap, now, *limits, mouse_xy=mouse[0], auto_range=args.range is None))
                if cv2.waitKey(66) & 255 in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=1)
        if not args.terminal:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
