# Author: Codex (IIC)
"""Index private B0 handoffs for video alignment, using only recorded clocks.

One CSV row per file. Retained ranges include their first and last samples.
Gap endpoints are adjacent retained samples over 40 ms apart. This describes
the saved trace, not a pause in DDS writes. Relative times use the operator's
handoff request as zero. No clock anchor means no UTC or KST estimate.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
from itertools import groupby
import json
from pathlib import Path


GAP_NS = 40_000_000
KST = timezone(timedelta(hours=9))
FIELDS = ("session", "status", "end", "samples", "retained_writes", "total_writes",
          "max_write_gap_ms", "gap_count", "request_utc", "request_kst",
          "retained_utc", "retained_kst", "gaps_utc", "gaps_kst",
          "retained_s_from_request", "gaps_s_from_request",
          "command_phase_s_from_request", "command_phase_utc", "command_phase_kst")


def describe(data):
    if data["clock"] != "monotonic_ns":
        raise ValueError("unrecognized clock")
    rows = data["samples"]
    times = [r["sample_ns"] for r in rows]
    request = data["times"]["request_ns"]
    saved = sum("write_ns" in r for r in rows)
    if saved > data["writes"] or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("inconsistent writes or sample order")
    anchor = data.get("clock_anchor")
    cuts = [i for i in range(1, len(times)) if times[i]-times[i-1] > GAP_NS]
    gaps = [(times[i-1], times[i]) for i in cuts]
    ranges, commands = [], []
    for start, stop in zip([0]+cuts, cuts+[len(rows)]):
        if start == stop:
            continue
        ranges.append((times[start], times[stop-1]))
        # Equal commands across a missing interval are distinct observations.
        for key, group in groupby(rows[start:stop], key=intent):
            if key:
                stamps = [r["sample_ns"] for r in group]
                commands.append((stamps[0], stamps[-1], key))

    result = dict(status="anchored" if anchor else "relative_only", end=data["end"],
                  samples=len(times), retained_writes=saved, total_writes=data["writes"],
                  max_write_gap_ms=data["max_gap_ns"]/1e6, gap_count=len(gaps))
    if not rows:
        result["status"] = "no_samples"

    def intervals(unit, fmt):
        result["retained_"+unit] = " | ".join(f"{fmt(a)} ~ {fmt(b)}" for a, b in ranges)
        result["gaps_"+unit] = " | ".join(f"{fmt(a)} ~ {fmt(b)}" for a, b in gaps)
        result["command_phase_"+unit] = " | ".join(
            f"{fmt(a)} ~ {fmt(b)} {label}" for a, b, label in commands)

    intervals("s_from_request", lambda stamp: f"{(stamp-request)/1e9:.6f}")
    if anchor:
        offset = anchor["unix_ns"] - anchor["monotonic_ns"]
        for unit, zone in (("utc", timezone.utc), ("kst", KST)):
            def fmt(stamp, tz=zone):
                seconds, ns = divmod(stamp+offset, 1_000_000_000)
                at = datetime.fromtimestamp(seconds, tz).replace(microsecond=ns//1000)
                return at.isoformat(timespec="milliseconds")

            result["request_"+unit] = fmt(request)
            intervals(unit, fmt)
    return result


def intent(row):
    if "command" not in row:
        return ""
    label = row["command"] + "/" + row.get("step_phase", "?")
    if "speed_m_s" in row:
        label += f" {row['speed_m_s']:g} m/s"
    return label


def export(root, output):
    if not root.is_dir():
        raise ValueError("missing input directory")
    if any((p/".git").exists() for p in output.resolve().parents):
        raise ValueError("save the private CSV outside Git")
    reports = []
    for path in sorted(root.rglob("handoff.json")):
        try:
            raw = path.read_text(encoding="utf-8")
            report = describe(json.loads(raw)) if raw.strip() else dict(status="empty")
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            report = dict(status="unreadable")
        reports.append(dict(session=str(path.parent.relative_to(root)), **report))
    reports.sort(key=lambda r: r.get("request_utc", "~"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(reports)
    return dict(Counter(row["status"] for row in reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new private CSV outside the checkout")
    parser.add_argument("--root", type=Path, default=Path("/workspace/runs"))
    args = parser.parse_args()
    print(export(args.root, args.output))
