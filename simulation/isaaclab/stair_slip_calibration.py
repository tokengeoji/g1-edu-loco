# Author: Codex (IIC)
"""Characterize simulated standing noise and planted approach transitions separately."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_slip import DT, LoadedFootSlip, SPEED_FLOOR_M_S, WINDOW_TICKS, slip_criteria
from simulation.isaaclab.stair_slip_replay import LOAD_FEATURES


def spans(eligible):
    changes = np.diff(np.r_[False, eligible, False].astype(np.int8))
    return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True)


def quantiles(values):
    return {name: float(np.quantile(values, q)) for name, q in
            (("median", .5), ("p95", .95), ("p99", .99), ("p995", .995), ("p999", .999), ("max", 1.))}


def pools(receipt_path):
    receipt = json.loads(receipt_path.read_text())
    if (receipt["foot_surface_load_features"] != LOAD_FEATURES or receipt["status"] != "recorded"
            or receipt["physics_dt_s"] != DT):
        raise ValueError("Calibration needs a complete force and point-velocity archive")
    dataset = receipt_path.parent / receipt["dataset"]["path"]
    with dataset.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != receipt["dataset"]["sha256"]:
            raise ValueError("Calibration archive digest mismatch")
    with np.load(dataset, allow_pickle=False) as a:
        p = {k: a["physics_" + k] for k in ("slot", "accepted_tick", "foot_surface_load", "forbidden_normal_n",
                                              "route_exit", "foot_pose", "torso_pose", "nonfoot_upward_load_by_link")}
    groups = {"stationary": [], "walking": []}
    for lane in receipt["lanes"]:
        idx = lane["slot"]
        mask = p["slot"] == idx
        ticks = p["accepted_tick"][mask]
        if not np.array_equal(ticks, np.arange(1, lane["accepted_ticks"] + 1)):
            raise ValueError("Calibration found a gap in accepted physics")
        if lane["course_geometry"]["command_start_s"] != 1.:
            raise ValueError("Expected one-second standing start")
        force = p["foot_surface_load"][mask]
        load = force[..., 1].sum(axis=2)
        speed = np.divide(force[..., 2].sum(axis=2), load, where=load > 0, out=np.zeros_like(load))
        surfaces = receipt["surface_names"]
        approach = surfaces.index("iic_upper_approach" if lane["course"] == "down" else "iic_approach")
        feet = p["foot_pose"][mask]
        stable = 1 - 2 * np.square(p["torso_pose"][mask, 4:6]).sum(axis=1) >= .90
        clean = (stable & (p["forbidden_normal_n"][mask] == 0) & ~p["route_exit"][mask]
                 & (p["nonfoot_upward_load_by_link"][mask].sum(axis=1) == 0))
        for foot in range(2):
            normal = clean & (load[:,foot] >= lane["support"]["support_threshold_n"])
            normal &= load[:,foot] == force[:,foot,approach,1]
            for name, period in (("stationary", (ticks >= 101) & (ticks <= 500)), ("walking", ticks >= 501)):
                for i, j in spans(normal & period):
                    if j - i < 20:
                        continue
                    xy = feet[i:j,foot,:2]
                    radius = np.linalg.norm(xy - np.median(xy, axis=0), axis=1).max()
                    # Independent kinematic screen; short touchdown and unloading transients stay in a span.
                    if radius <= .015:
                        groups[name].append((idx, foot, int(ticks[i]), speed[i:j,foot], float(radius)))
    return receipt, groups


def describe(pieces, floor):
    speeds = [p[3] for p in pieces]
    bursts = [s[i:j] for s in speeds for i, j in spans(s > floor)]
    by_foot = defaultdict(list)
    for slot, foot, start, speed, _ in pieces:
        by_foot[(slot,foot)].append((start, speed))
    maxima = []
    violation_feet = 0
    for events in by_foot.values():
        n = max(start + len(s) for start,s in events)
        signal = np.zeros(n)
        for start, s in events:
            signal[start:start + len(s)] = s
        cumulative = np.r_[0., np.cumsum(np.maximum(signal - floor, 0.) * DT)]
        addresses = np.arange(len(cumulative))
        maxima.append(np.max(cumulative - cumulative[np.maximum(0, addresses - WINDOW_TICKS)]))
        monitor = LoadedFootSlip()
        for tick, s in enumerate(signal[1:], 1):
            # Normal force is already selected independently. A zero-speed gap is unloaded here.
            monitor.observe(tick, (1.,0.) if s else (0.,0.), (s,0.), .5)
        violation_feet += monitor.witness is not None
    return dict(foot_spans=len(speeds), loaded_foot_ticks=sum(map(len, speeds)), distinct_lane_feet=len(by_foot),
                max_foot_origin_radius_m=max(p[4] for p in pieces), span_length_s=quantiles([len(s)*DT for s in speeds]),
                loaded_speed_m_s=quantiles(np.concatenate(speeds)),
                burst_duration_s=quantiles([len(s)*DT for s in bursts]) if bursts else None,
                burst_path_m=quantiles([s.sum()*DT for s in bursts]) if bursts else None,
                peak_1s_excess_path_m_per_lane_foot=quantiles(maxima), lane_feet_exceeding_frozen_rule=violation_feet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference, groups = pools(args.reference)
    standing = np.concatenate([span[3] for span in groups["stationary"]])
    floor = math.ceil(np.quantile(standing, .999) * 100) / 100
    if not math.isclose(floor, SPEED_FLOOR_M_S):
        raise ValueError("Reference speed floor differs from the frozen implementation")
    def result(record, selected):
        return dict(checkpoint_sha256=record["checkpoint_sha256"], run_id=record["run_id"],
                    dataset_sha256=record["dataset"]["sha256"],
                    **{name:describe(pieces, floor) for name,pieces in selected.items()})
    fit = result(reference, groups)
    walk = fit["walking"]
    resolved = dict(speed_floor_m_s=floor,
                    max_contiguous_above_floor_s=math.ceil(walk["burst_duration_s"]["p995"]/DT)*DT,
                    max_contiguous_above_floor_path_m=math.ceil(walk["burst_path_m"]["p995"]*1000)/1000,
                    max_window_excess_distance_m=math.ceil(walk["peak_1s_excess_path_m_per_lane_foot"]["p995"]*1000)/1000)
    spec = slip_criteria()
    if not all(math.isclose(spec[k],v) for k,v in resolved.items()):
        raise ValueError("Rounded reference tolerances differ from the frozen implementation")
    held, held_groups = pools(args.holdout)
    if held["checkpoint_sha256"] == reference["checkpoint_sha256"]:
        raise ValueError("Holdout checkpoint must be independent")
    document = dict(reference=fit, holdout=result(held,held_groups), frozen_rule=spec,
                    pools="Flat approach; top load >=0.1 bodyweight, only that surface, upright >=0.90, no "
                          "body/forbidden contact or exit; each contiguous span >=40ms, foot origin within "
                          "15mm planar radius of its median. Standing ticks 101–500; commanded walking ticks >=501.",
                    method="Stationary speed p99.9 rounded upward to 0.01 m/s. Walking burst duration/path and "
                           "per-foot maximum 1s excess distance p99.5 rounded up to a physics tick or 1mm. "
                           "Nonselected walking periods contribute zero to reference windows. Measured contact "
                           "speed can contain real motion as well as solver noise; quantiles are simulator tolerances.")
    with args.output.open("x") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
