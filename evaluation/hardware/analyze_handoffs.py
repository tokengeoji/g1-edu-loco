# Author: Codex (IIC)
"""Offline B0 handoff summaries. Keep the output with private run data."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import pc2_stairs as pc
else:
    import pc2_stairs as pc

from g1_teleop.sole_geometry import soles
from g1stairs.monitoring.telemetry import JOINT_NAMES


def limits(policy):
    pc.check_mapping(policy)
    order = np.argsort(policy.sdk)
    return dict(speed=policy.speed[order], torque=policy.effort[order],
                low=np.maximum(policy.lower, policy.urdf[:, 0])[order],
                high=np.minimum(policy.upper, policy.urdf[:, 1])[order])


def samples(data):
    if data["clock"] != "monotonic_ns" or data["order"] != "sdk":
        raise ValueError("expected monotonic_ns and SDK joint order")
    rows = data["samples"]
    if not rows:
        raise ValueError("no samples")
    values = {}
    for key, n in (("q", 29), ("dq", 29), ("tau_est", 29), ("motor_mode", 29),
                   ("motorstate", 29), ("wxyz", 4), ("gyro", 3)):
        a = np.asarray([r[key] for r in rows], float)
        if a.shape != (len(rows), n) or not np.isfinite(a).all():
            raise ValueError("invalid " + key)
        values[key] = a
    values["time"] = np.array([r["sample_ns"] for r in rows], dtype=np.int64)
    if (np.diff(values["time"]) <= 0).any():
        raise ValueError("sample order")
    writes = values["written"] = np.array(["write_ns" in r for r in rows])
    if writes.sum() > data["writes"]:
        raise ValueError("write count")
    # An absent write is never a zero target, including the final rejected tick.
    for key in ("target", "demand_nm"):
        a = np.full_like(values["q"], np.nan)
        if writes.any():
            saved = np.asarray([r[key] for r in rows if "write_ns" in r], float)
            if saved.shape != (writes.sum(), 29) or not np.isfinite(saved).all():
                raise ValueError("invalid " + key)
            a[writes] = saved
        values[key] = a
    values["target_minus_q"] = values["target"] - values["q"]
    return values


def axis_stats(values, bounds, **labels):
    written = values["written"]
    for i, name in enumerate(JOINT_NAMES):
        out = dict(labels, sdk=i, joint=name, samples=len(written), saved_writes=int(written.sum()),
                   min_rad=bounds["low"][i], max_rad=bounds["high"][i],
                   max_rad_s=bounds["speed"][i], max_nm=bounds["torque"][i])
        for key in ("motor_mode", "motorstate"):
            out[key] = "|".join(str(int(a)) for a in np.unique(values[key][:, i]))
        for key in ("q", "dq", "tau_est", "target", "demand_nm", "target_minus_q"):
            a = values[key][:, i]
            sent = key in ("target", "demand_nm", "target_minus_q")
            if sent:
                a = a[written]
            out[key+"_min"] = a.min() if a.size else None
            out[key+"_max"] = a.max() if a.size else None
            out[key+"_abs_peak"] = abs(a).max() if a.size else None
            if labels:
                out[key+"_first"] = a[0] if a.size else None
                out[key+"_last"] = a[-1] if a.size else None
            if key in ("q", "target"):
                outside = (a < out["min_rad"]) | (a > out["max_rad"])
                out[key+"_outside"] = int(outside.sum())
            elif key in ("dq", "tau_est", "demand_nm"):
                limit = out["max_rad_s" if key == "dq" else "max_nm"]
                out[key+"_peak_ratio"] = abs(a).max()/limit if a.size else None
                out[key+"_outside"] = int((abs(a) > limit).sum())
        yield out


def pose(q, quat):
    left, right = soles(q, quat)
    w, x, y, z = quat / np.linalg.norm(quat)
    return dict(roll_deg=np.degrees(np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y))),
                pitch_deg=np.degrees(np.arcsin(np.clip(2*(w*y-z*x), -1., 1.))),
                yaw_deg=np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))),
                left_x_m=left[0], left_z_m=left[1], right_x_m=right[0], right_z_m=right[1],
                left_minus_right_x_m=left[0]-right[0], left_minus_right_z_m=left[1]-right[1])


def windows(values):
    """Pre-write, first 200 from first write, then the remaining saved samples."""
    indices = np.flatnonzero(values["written"])
    n = len(values["time"])
    first = int(indices[0]) if indices.size else n
    for label, a, b in (("before", 0, first), ("first", first, first+200),
                        ("tail", first+200, n)):
        if a < n and b > a:
            yield label, {k: v[a:b] for k, v in values.items()}


def next_pd_bounds(policy, values):
    """Conservative one-tick envelope at the last unwritten observation.

    For fixed q,dq, ankle damping is independent of the new position target.
    A 5 ms slew changes PD by at most kp * speed * dt, even for a shorter tick.
    This does not recover the rejected destination or approve any command.
    """
    if (len(values["time"]) < 2 or values["written"][-1] or not values["written"][-2]
            or values["time"][-1] - values["time"][-2] > pc.MAX_AGE):
        return {}
    _, ratio = pc.virtual_pd(policy, values["q"][-1, policy.sdk],
                             values["dq"][-1, policy.sdk], values["target"][-2, policy.sdk])
    change = policy.kp * policy.speed * pc.MOTOR_DT / policy.effort
    upper = ratio + change
    return dict(next_pd_max_lower_ratio=max(0., float((ratio-change).max())),
                next_pd_max_upper_ratio=float(upper.max()),
                next_pd_upper_joint=policy.names[int(upper.argmax())])


def session(data, values, bounds):
    rows = data["samples"]
    t = values["time"]
    writes = values["written"]
    summary = dict(end=data["end"], samples=len(t), saved_writes=int(writes.sum()),
                   total_writes=data["writes"], max_write_gap_ms=data["max_gap_ns"]/1e6,
                   max_saved_sample_gap_ms=np.diff(t).max(initial=0)/1e6,
                   saved_span_s=(t[-1]-t[0])/1e9,
                   last_sample_written=bool(writes[-1]))
    for stamp in ("low_ns", "imu_ns"):
        summary["max_"+stamp[:-3]+"_age_ms"] = max(r["sample_ns"]-r[stamp] for r in rows)/1e6
    sent = [r for r in rows if "write_ns" in r]
    summary["max_written_policy_age_ms"] = max(
        ((r["write_ns"]-r["policy_sample_ns"])/1e6 for r in sent), default=None)
    for label, part in windows(values):
        summary[label+"_samples"] = len(part["time"])
        summary[label+"_span_ms"] = (part["time"][-1]-part["time"][0])/1e6
        summary[label+"_peak_gyro_rad_s"] = np.linalg.norm(part["gyro"], axis=1).max()
        poses = [pose(q, quat) for q, quat in zip(part["q"], part["wxyz"])]
        for key in ("roll_deg", "pitch_deg", "left_minus_right_x_m", "left_minus_right_z_m"):
            summary[label+"_abs_peak_"+key] = max(abs(p[key]) for p in poses)
    for label, index in (("start", 0), ("last20_start", max(0, len(t)-20)), ("last", -1)):
        for key, value in pose(values["q"][index], values["wxyz"][index]).items():
            summary[label+"_"+key] = value
    for i, axis in enumerate("xyz"):
        summary["last_gyro_"+axis+"_rad_s"] = values["gyro"][-1, i]
    summary["last20_span_ms"] = (t[-1]-t[max(0, len(t)-20)])/1e6
    for key, limit in (("dq", "speed"), ("tau_est", "torque"), ("demand_nm", "torque")):
        ratios = abs(values[key])/bounds[limit]
        if np.isfinite(ratios).any():
            r, i = np.unravel_index(np.nanargmax(ratios), ratios.shape)
            summary[key+"_peak_joint"] = JOINT_NAMES[i]
            summary[key+"_peak_ratio"] = ratios[r, i]
            summary[key+"_peak_ms_to_end"] = (t[-1]-t[r])/1e6
    return summary


def export(root, output, bounds, policy=None):
    tables = {name: [] for name in ("sessions", "by_session", "by_window", "by_axis", "unreadable")}
    all_values = []
    for path in sorted(root.rglob("handoff.json")):
        label = str(path.parent.relative_to(root))
        try:
            data = json.loads(path.read_text())
            values = samples(data)
            report = session(data, values, bounds)
            if policy is not None and "가상 PD 토크 상한 초과" in data["end"]:
                report.update(next_pd_bounds(policy, values))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            tables["unreadable"].append(dict(session=label, reason=str(exc)))
            continue
        modified = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        tables["sessions"].append(dict(session=label, file_mtime_utc=modified.isoformat(), **report))
        tables["by_session"].extend(axis_stats(values, bounds, session=label))
        for period, part in windows(values):
            tables["by_window"].extend(axis_stats(part, bounds, session=label, window=period))
        all_values.append(values)
    if all_values:
        merged = {k: np.concatenate([v[k] for v in all_values]) for k in all_values[0]}
        tables["by_axis"].extend(axis_stats(merged, bounds))
    output.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        if table:
            fields = list(dict.fromkeys(k for row in table for k in row))
            with (output/(name+".csv")).open("x", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fields)
                writer.writeheader()
                writer.writerows(table)
    return {name: len(table) for name, table in tables.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new private output directory")
    parser.add_argument("--root", type=Path, default=Path("/workspace/runs"))
    parser.add_argument("--bundle", type=Path, default=pc.BUNDLE)
    args = parser.parse_args()
    policy = pc.JointLayout(pc.bundle(args.bundle))
    print(export(args.root, args.output, limits(policy), policy))
