# Author: Codex (IIC)
"""Measure frozen fixed-grid evaluations and replay candidate dwell gates on 5 cm tread contacts."""
import argparse
from collections import Counter
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_course import MIN_SUPPORT_BODYWEIGHT, strict_course_report_valid
from simulation.isaaclab.stair_command import OPERATOR_CLOCK_PROTOCOL, verify_archived_commands
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_slip import MATERIAL_GAIT_RULE_ID, SAFE_GAIT_RULE_ID
from simulation.isaaclab.stair_contacts import MIN_TOP_NORMAL_Z

DT_MS = 2
DURATIONS = (100, 120, 150)
KINDS = ("up", "down", "continuous")


def streak(mask):
    """For each tick, count consecutive true ticks ending there."""
    idx = np.arange(1, len(mask) + 1)
    return idx - np.maximum.accumulate(np.where(mask, 0, idx))


def measure_event(lane, surface, foot, step, arrival, samples, points, ticks, share_load, surface_id, tick_records=None):
    geometry = lane["course_geometry"]["geometry"]
    weight = lane["support"]["support_threshold_n"] / MIN_SUPPORT_BODYWEIGHT
    normal, weighted_speed = samples[:, foot, surface_id, 1:].T
    speed = np.divide(weighted_speed, normal, out=np.zeros_like(normal), where=normal > 0)
    # Center of pressure and load use world-up components of the top contact forces.
    tick_index = ticks - 1
    vertical = points[:, 0] * points[:, 6]
    def summed(values):
        return np.bincount(tick_index, weights=values, minlength=len(normal))
    load = summed(vertical)
    x = np.divide(summed(vertical * points[:, 1]), load, out=np.zeros_like(load), where=load > 0)
    y = np.divide(summed(vertical * points[:, 2]), load, out=np.zeros_like(load), where=load > 0)
    if not np.allclose(normal, summed(points[:, 0]), rtol=1e-6, atol=1e-5):
        raise ValueError("Top contacts disagree with archived per-foot forces")
    origin = geometry["descent_start_x_m"] if surface.startswith("iic_down_tread") else geometry["start_x_m"]
    lo = origin + (step - 1) * lane["going_m"]
    margin = np.minimum.reduce([x - lo, lo + lane["going_m"] - x,
                                geometry["width_m"] / 2 - abs(y - lane["lane_world_y_m"])])
    # Use the entire uninterrupted loaded bout containing the original 40 ms award.
    loaded = normal >= lane["support"]["support_threshold_n"]
    anchor = round(arrival * 1000 / DT_MS) - 1
    if not loaded[anchor]:
        raise ValueError("Legacy support award missing its physical contact")
    lo = anchor
    while lo and loaded[lo - 1]:
        lo -= 1
    hi = anchor + 1
    while hi < len(normal) and loaded[hi]:
        hi += 1
    # Collision/slip/etc on the last accepted tick is ineligible. For a rejected
    # hardware candidate the preceding accepted tick still belongs to the bout.
    if hi == len(normal) and lane["outcome"] not in ("hardware_limit_exceeded", "complete", "deadline"):
        hi -= 1
    s = slice(lo, hi)
    fraction = load[s] / weight
    if not len(fraction):
        raise ValueError("Empty ordered support bout")
    basic = (fraction >= .35) & (speed[s] <= .06)
    qualified = basic & (margin[s] >= .015)
    final_transfer = streak((2 * load[s] >= share_load[s]) & (load[s] > 0)) >= 20
    windows = DT_MS * streak(qualified)
    max_ms = int(max(windows[final_transfer], default=0))
    if tick_records is not None:
        for offset, tick in enumerate(range(lo, hi)):
            tick_records.append(dict(slot=lane["slot"], course=lane["course"], surface=surface, foot=foot,
                                     tick=tick + 1, vertical_load_bw=fraction[offset],
                                     tangent_m_s=speed[tick], interior_margin_mm=1000 * margin[tick],
                                     top_load_share=load[tick] / share_load[tick] if share_load[tick] else 0.))
    row = dict(slot=lane["slot"], course=lane["course"], going_m=lane["going_m"], surface=surface,
               foot=foot, legacy_award_s=arrival, episode_outcome=lane["outcome"], start_tick=lo + 1,
               end_tick=hi, dwell_ms=DT_MS * len(fraction), median_load_bw=float(np.median(fraction)),
               median_tangent_m_s=float(np.median(speed[s])), min_margin_mm=float(margin[s].min() * 1000),
               load_only_ms=int(streak(fraction >= .35).max() * DT_MS),
               speed_only_ms=int(streak(speed[s] <= .06).max() * DT_MS),
               load_speed_ms=int(streak(basic).max() * DT_MS), interior_ms=int(windows.max()),
               qualified_ms=max_ms, ended_at_episode_end=hi >= len(normal)-1)
    row.update({f"pass_{ms}ms": int(max_ms >= ms) for ms in DURATIONS})
    return row


def score(receipt_path):
    receipt = json.loads(receipt_path.read_text())
    dataset = receipt_path.parent / receipt["dataset"]["path"]
    if (file_sha256(receipt_path) != receipt_path.parent.name or file_sha256(dataset) != receipt["dataset"]["sha256"]
            or file_sha256(Path(receipt["checkpoint_path"])) != receipt["checkpoint_sha256"]
            or receipt["physics_dt_s"] != .002 or receipt["gait_rule_id"] != MATERIAL_GAIT_RULE_ID
            or receipt["policy_mode"] != "student_mean" or receipt["status"] != "recorded"
            or receipt["reset_metadata"]["profile"] != "release" or receipt["reset_metadata"]["reset_deltas"] is not None
            or receipt["behavior_log_std"] is not None or receipt["error"] is not None):
        raise ValueError("Unverified strict frozen panel")
    if SAFE_GAIT_RULE_ID != MATERIAL_GAIT_RULE_ID:
        raise ValueError("Set G1_STAIR_MATERIAL_PHASE=1 and G1_STAIR_SLIP_ESTIMATOR=material-displacement-v2")
    verify_archived_commands(dataset, receipt, OPERATOR_CLOCK_PROTOCOL)
    lanes = receipt["lanes"]
    grid = {(l["course"], round(l["rise_m"]*1000), round(l["going_m"]*1000)) for l in lanes}
    if len(lanes) != 75 or grid != set(product(KINDS, (50,65,100,150,200), (250,260,275,290,300))):
        raise ValueError("Expected one episode per fixed grid cell")
    # Fetch each compressed column only once.
    columns = ("physics_slot", "physics_accepted_tick", "physics_foot_surface_load", "physics_torso_pose",
               "contact_slot", "contact_accepted_tick", "contact_sensor_id", "contact_surface_id", "contact_points")
    with np.load(dataset, allow_pickle=False) as data:
        arrays = {name: data[name] for name in columns}
    rows, events, tick_records = [], [], []
    for lane in lanes:
        slot = lane["slot"]
        support = lane["support"]
        meta = lane["course_geometry"]
        if (meta["command_protocol"] != "operator-clock-v1" or meta["geometry"]["step_count"] != 4
                or any(support[k] != lane["accepted_ticks"] for k in
                       ["slip_checked_ticks", "gait_checked_ticks", "contact_balance_route_checked_ticks"])
                or support["outcome"] != lane["outcome"] or not lane["outcome"]
                or lane["outcome"] in ("collector_cut", "collection_error", "interrupted")):
            raise ValueError("Incomplete or mismatched evaluation lane")
        contact = support["forbidden_contact"] or {}
        collision = lane["outcome"] in ("foot_side_collision", "body_collision")
        first = collision and contact["surface"] == "iic_tread_1"
        lip = (collision and lane["course"] == "down" and contact["surface"] == "iic_upper_approach"
               and abs(contact["point_w"][0] - meta["geometry"]["start_x_m"]) <= .02)
        mask = arrays["physics_slot"] == slot
        if not np.array_equal(arrays["physics_accepted_tick"][mask], np.arange(1, lane["accepted_ticks"] + 1)):
            raise ValueError("Physics tick sequence incomplete")
        pose = arrays["physics_torso_pose"][mask]
        w, x, y, z = pose[:, 3:].T
        yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        safe = strict_course_report_valid(support, expected_rule_id=MATERIAL_GAIT_RULE_ID)
        if safe != (lane["outcome"] == "complete"):
            raise ValueError("Strict completion mismatch")
        rows.append(dict(slot=slot, course=lane["course"], going_m=lane["going_m"], rise_m=lane["rise_m"],
                         outcome=lane["outcome"], first_tread=int(first), departure_lip=int(lip),
                         ordered=support["ascent_levels"] + support["descent_levels"], safe=int(safe),
                         lateral_mae_m=float(np.abs(pose[:,1]-lane["lane_world_y_m"]).mean()),
                         yaw_mae_deg=float(np.degrees(np.abs(yaw)).mean())))
        if lane["rise_m"] != .05:
            continue
        selected = (arrays["contact_slot"] == slot) & (arrays["contact_sensor_id"] < 2)
        pts = arrays["contact_points"][selected]
        foot_ids = arrays["contact_sensor_id"][selected]
        ids = arrays["contact_surface_id"][selected]
        t = arrays["contact_accepted_tick"][selected]
        top = (pts[:,0] > 0) & (pts[:,6] >= MIN_TOP_NORMAL_Z)
        total_top = np.bincount(t[top]-1, weights=pts[top,0]*pts[top,6], minlength=len(pose))
        samples = arrays["physics_foot_surface_load"][mask]
        for flight in ("ascent", "descent"):
            prefix = "iic_down_tread" if flight == "descent" and lane["course"] == "continuous" else "iic_tread"
            for step, awards in enumerate(support[flight+"_support_times_s"], 1):
                candidates = [(v,f) for f,v in enumerate(awards) if v is not None]
                if not candidates:
                    continue
                arrival, foot = min(candidates)
                surface = f"{prefix}_{step}"
                sid = receipt["surface_names"].index(surface)
                choose = top & (ids == sid) & (foot_ids == foot)
                event = measure_event(lane, surface, foot, step, arrival, samples, pts[choose], t[choose], total_top, sid, tick_records)
                event["followed_by_next_ordered_tread"] = int(step < support[flight + "_levels"])
                events.append(event)
    if len(events) != sum(row["ordered"] for row in rows if row["rise_m"] == .05):
        raise ValueError("Missing ordered 5 cm events")
    return rows, events, tick_records, receipt


def quantiles(values):
    return np.percentile(values, [10, 50, 90]).tolist() if values else None


def qualified_prefix(events, ms):
    """Conservative sensitivity on first-awarded bouts, counting only contiguous route prefixes."""
    levels = 0
    starts = 0
    for slot in sorted({event["slot"] for event in events}):
        lane = [event for event in events if event["slot"] == slot]
        for index, event in enumerate(lane):
            if not event[f"pass_{ms}ms"]:
                break
            levels += 1
            starts += int(index == 0)
    return dict(first_step_episodes=starts, ordered_steps=levels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, events, tick_records, receipt = score(args.receipt)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, values in [("conditions", rows), ("supports", events), ("support-ticks", tick_records)]:
        with (args.output / (name+".csv")).open("w", newline="") as stream:
            if values:
                writer = csv.DictWriter(stream, fieldnames=values[0].keys())
                writer.writeheader()
                writer.writerows(values)
    summary = {}
    for kind in (*KINDS, "all"):
        cells = [r for r in rows if kind == "all" or r["course"] == kind]
        supports = [r for r in events if kind == "all" or r["course"] == kind]
        ticks = [r for r in tick_records if kind == "all" or r["course"] == kind]
        summary[kind] = dict(episodes=len(cells), first_tread=sum(r["first_tread"] for r in cells),
                             departure_lip=sum(r["departure_lip"] for r in cells),
                             ordered=sum(r["ordered"] for r in cells), safe=sum(r["safe"] for r in cells),
                             outcomes=dict(Counter(r["outcome"] for r in cells)),
                             lateral_mae_m=np.mean([r["lateral_mae_m"] for r in cells]),
                             yaw_mae_deg=np.mean([r["yaw_mae_deg"] for r in cells]),
                             supports_5cm=len(supports), episodes_with_support_5cm=len({r["slot"] for r in supports}),
                             quantiles_p10_p50_p90={k:quantiles([r[k] for r in supports]) for k in
                                                   ("dwell_ms", "median_load_bw", "median_tangent_m_s", "qualified_ms")},
                             support_ticks_5cm=len(ticks),
                             tick_quantiles_p10_p50_p90={k:quantiles([r[k] for r in ticks]) for k in
                                                        ("vertical_load_bw", "tangent_m_s", "interior_margin_mm")},
                             passing_150ms_by_gate={k:sum(r[k] >= 150 for r in supports) for k in
                                                    ("dwell_ms", "load_only_ms", "speed_only_ms", "load_speed_ms",
                                                     "interior_ms", "qualified_ms")},
                             prefix_by_dwell={ms:qualified_prefix(supports, ms) for ms in DURATIONS},
                             passing={ms:sum(r[f"pass_{ms}ms"] for r in supports) for ms in DURATIONS})
    output = dict(checkpoint_sha256=receipt["checkpoint_sha256"], receipt_sha256=file_sha256(args.receipt),
                  dataset_sha256=receipt["dataset"]["sha256"], seed=receipt["seed"], by_course=summary)
    (args.output/"summary.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
