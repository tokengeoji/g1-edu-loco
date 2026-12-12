# Author: Codex (IIC)
"""Replay the supervisor on recorded policy decisions; score optical estimates against withheld labels."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_entry_readiness import StairEntryReadiness, _rotate
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_policy import load_config


def relative_feet(torso, feet):
    q = torso[3:] * np.array([1., -1., -1., -1.])
    xyz = _rotate(q, feet[:, :3] - torso[:3])
    fq = feet[:, 3:]
    orientation = np.column_stack((q[0]*fq[:, 0] - fq[:, 1:] @ q[1:],
                                  q[0]*fq[:, 1:] + fq[:, :1]*q[1:] + np.cross(q[1:], fq[:, 1:])))
    return np.column_stack((xyz, orientation))


def score_exposure(tick, pose, lane, estimate):
    distance = lane["course_geometry"]["geometry"]["start_x_m"] - pose[0]
    if tick < 490 or not .40 < distance < 1.10:
        return None
    q = pose[3:]
    yaw = np.arctan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
    signed_rise = lane["rise_m"] * (-1 if lane["course"] == "down" else 1)
    if estimate is None:
        return [distance, False, False, None, None, None, None]
    center = estimate.center
    return [distance, True, center is not None, abs(estimate.x*np.cos(yaw) - distance),
            abs(np.arctan(estimate.slope) - yaw),
            None if center is None else abs(center + pose[1] - lane["lane_world_y_m"]), abs(estimate.rise-signed_rise)]


def replay_lane(lane, camera, data):
    slot = lane["slot"]
    gate = StairEntryReadiness(1, camera)
    exposures = np.flatnonzero(data["depth_slot"] == slot)
    actions = np.flatnonzero(data["action_slot"] == slot)
    physical = np.flatnonzero(data["physics_slot"] == slot)
    start = lane["initial_state"]
    ticks = np.r_[0, data["physics_accepted_tick"][physical]]
    torso = np.concatenate(([start["torso_pose"]], data["physics_torso_pose"][physical]))
    feet = np.concatenate(([start["foot_pose"]], data["physics_foot_pose"][physical]))
    if not np.array_equal(ticks, np.arange(len(ticks))):
        raise ValueError("Missing native physical sample")
    phases, reasons, releases, frames = set(), Counter(), [], []
    transfer_tick = None
    next_frame = 0
    for action in actions:
        tick = int(data["action_episode_tick"][action])
        while next_frame < len(exposures):
            index = exposures[next_frame]
            exposure_tick = int(data["depth_exposure_tick"][index])
            if exposure_tick > tick:
                break
            measured = torso[exposure_tick]
            gate.capture(exposure_tick, data["depth_raw_axial_m"][index:index+1], measured[None, 3:])
            error = score_exposure(exposure_tick, measured, lane, gate.edge[0])
            if error is not None:
                frames.append(error)
            next_frame += 1
        gate.command(tick, data["action_command"][action:action+1],
                     data["action_observed_gravity"][action:action+1], data["action_observed_angular"][action:action+1],
                     relative_feet(torso[tick], feet[tick])[None, ...])
        decision = gate.last[0]
        phases.add(gate.phase[0])
        reasons[decision["reason"]] += 1
        if decision["reason"] == "aligned_stance":
            releases.append(dict(tick=tick, measured_edge_m=decision["edge_m"], measured_center_m=decision["center_offset_m"],
                                 truth_edge_m=float(lane["course_geometry"]["geometry"]["start_x_m"]-torso[tick, 0])))
        if transfer_tick is None and gate.phase[0] == "traverse":
            transfer_tick = tick
    qualified = (data["physics_ascent_levels"][physical]+data["physics_descent_levels"][physical]).max() > 0
    return dict(slot=slot, course=lane["course"], rise=lane["rise_m"], stats=frames, phases=sorted(phases),
                reasons=dict(reasons), released=releases, transfer_tick=transfer_tick, last=gate.last[0],
                physical_support=bool(qualified))


def summarize(lanes):
    records = [item for lane in lanes for item in lane["stats"]]
    errors = np.array([r[3:] for r in records], dtype=float)
    distances = [r["truth_edge_m"] for lane in lanes for r in lane["released"]]
    def quantiles(p):
        return [float(np.nanpercentile(col, p)) if np.isfinite(col).any() else None for col in errors.T]
    return dict(lanes=len(lanes), frames=len(records), edge=sum(r[1] for r in records),
                both_sides=sum(r[2] for r in records), median=quantiles(50), p95=quantiles(95),
                release=sum(bool(l["released"]) for l in lanes), transfer_proxy=sum(l["transfer_tick"] is not None for l in lanes),
                physical_qualified=sum(l["physical_support"] for l in lanes),
                proxy_and_physical=sum(l["transfer_tick"] is not None and l["physical_support"] for l in lanes),
                release_true_distance_range=[min(distances), max(distances)] if distances else None,
                reasons=dict(sum((Counter(l["reasons"]) for l in lanes), Counter())))


def audit(path, model):
    manifest = json.loads(path.read_text())
    raw = path.parent / manifest["dataset"]["path"]
    receipt_sha = file_sha256(path)
    if (file_sha256(raw) != manifest["dataset"]["sha256"] or receipt_sha != path.parent.name
            or manifest["status"] != "recorded" or manifest["policy_mode"] != "student_mean"):
        raise ValueError("Unexpected source data for fixed-policy replay")
    camera = load_config(model)["scene"]["camera"]
    with np.load(raw, allow_pickle=False) as archive:
        fields = ("depth_slot depth_exposure_tick depth_raw_axial_m action_slot action_episode_tick action_command "
                  "action_observed_gravity action_observed_angular physics_slot physics_accepted_tick physics_torso_pose "
                  "physics_foot_pose physics_ascent_levels physics_descent_levels").split()
        data = {key: archive[key] for key in fields}
    lanes = [replay_lane(lane, camera, data) for lane in manifest["lanes"]]
    summary = {k: summarize([l for l in lanes if k == "all" or l["course"] == k]) for k in ("up","down","continuous","all")}
    return dict(receipt=str(path),receipt_sha256=receipt_sha,dataset_sha256=manifest["dataset"]["sha256"],
                model_sha256=manifest["checkpoint_sha256"],
                filter="0.40 to 1.10 m true longitudinal torso-to-edge distance and camera exposure at or after tick 490. Ground truth used only to score.",
                error_columns=["forward_m","yaw_rad","center_m","signed_rise_m"],summary=summary,
                lanes=[{k:v for k,v in lane.items() if k != "stats"} for lane in lanes])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.receipt.resolve(), args.model), indent=2, allow_nan=False)+"\n")
