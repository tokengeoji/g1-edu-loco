# Author: Codex (IIC)
"""Compare recorded v1 and counterfactual bounded transfers against same-foot first-tread force."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_entry_optical_replay import relative_feet
from simulation.isaaclab.stair_entry_readiness_v2 import BoundedStairEntryReadiness
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_policy import load_config


def audit(receipt, model, *, ordinal=False):
    manifest = json.loads(receipt.read_text())
    raw = receipt.parent / manifest["dataset"]["path"]
    if (file_sha256(receipt) != receipt.parent.name or file_sha256(raw) != manifest["dataset"]["sha256"]
            or manifest["status"] != "recorded" or manifest["policy_mode"] != "student_mean"):
        raise ValueError("Expected an intact deterministic evaluation archive")
    with np.load(raw, allow_pickle=False) as archive:
        names = ("action_slot action_episode_tick action_requested_command action_observed_gravity action_observed_angular "
                 "action_entry_phase action_entry_swing_foot depth_slot depth_exposure_tick depth_raw_axial_m physics_slot "
                 "physics_accepted_tick physics_torso_pose physics_foot_pose physics_foot_surface_load "
                 "physics_ascent_levels physics_descent_levels").split()
        data = {name: archive[name] for name in names}
    camera = load_config(model)["scene"]["camera"]
    # The scoring reference is separate from supervisor inputs.
    first = manifest["surface_names"].index("iic_tread_1")
    modes = {lane["course_geometry"]["command_experiment"]["mode"] for lane in manifest["lanes"]}
    if len(modes) != 1 or (not ordinal and modes != {"random-speed-entry-v1"}):
        raise ValueError("Source command protocol mismatch")
    recorded = modes.pop()
    source_key = "observed_v2" if recorded.endswith("entry-v2") else "observed_v1"
    replay_key = "replayed_v3" if ordinal else "replayed_v2"
    lanes = [replay(lane, first, camera, data, ordinal, source_key, replay_key) for lane in manifest["lanes"]]
    def summary(key):
        claims = [l[key] for l in lanes if l[key] is not None]
        return dict(claimed=len(claims), same_foot_prior_40ms=sum(c["qualified"] for c in claims),
                    unmatched=sum(not c["qualified"] for c in claims))
    return dict(receipt=str(receipt), receipt_sha256=receipt.parent.name, dataset_sha256=file_sha256(raw),
                source_checkpoint=manifest["checkpoint_sha256"], trials=len(lanes),
                scoring="Actual same-side top contact >=10% body weight and load-weighted tangential speed <=0.20 m/s for 20 prior consecutive physics ticks through the 50 Hz decision.",
                physical_ordered_first_support=sum(l["physical_ordered_first_support"] for l in lanes),
                bounded_entry_released=sum(l["bounded_entry_release_tick"] is not None for l in lanes),
                **{source_key:summary(source_key), replay_key:summary(replay_key)}, lanes=lanes)


def replay(lane, first_tread, camera, data, ordinal, source_key, replay_key):
    slot = lane["slot"]
    actions = np.flatnonzero(data["action_slot"] == slot)
    exposures = np.flatnonzero(data["depth_slot"] == slot)
    physical = np.flatnonzero(data["physics_slot"] == slot)
    ticks = data["physics_accepted_tick"][physical]
    if not np.array_equal(ticks, np.arange(1, len(ticks)+1)):
        raise ValueError("Missing accepted physics sample")
    initial = lane["initial_state"]
    torso = np.concatenate(([initial["torso_pose"]], data["physics_torso_pose"][physical]))
    feet = np.concatenate(([initial["foot_pose"]], data["physics_foot_pose"][physical]))
    loads = data["physics_foot_surface_load"][physical, :, first_tread]
    qualified = (data["physics_ascent_levels"][physical]+data["physics_descent_levels"][physical]).max() > 0
    if ordinal:
        from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness
        local = OrdinalStairEntryReadiness(1, camera)
    else:
        local = BoundedStairEntryReadiness(1, camera)
    leg = None
    baseline = bounded = release = None
    exposures_used = 0
    reasons = Counter()
    for action in actions:
        tick = int(data["action_episode_tick"][action])
        while exposures_used < len(exposures):
            source = exposures[exposures_used]
            t = int(data["depth_exposure_tick"][source])
            if t > tick:
                break
            foot_input = (relative_feet(torso[t], feet[t])[None],) if ordinal else ()
            local.capture(t, data["depth_raw_axial_m"][source:source+1], torso[t:t+1, 3:], *foot_input)
            exposures_used += 1
        local.command(tick, data["action_requested_command"][action:action+1], data["action_observed_gravity"][action:action+1],
                      data["action_observed_angular"][action:action+1], relative_feet(torso[tick], feet[tick])[None])
        detail = local.last[0]
        reasons[detail["reason"]] += 1
        if local.phase[0] == "step" and release is None:
            release = tick
        if baseline is None and data["action_entry_phase"][action] == b"traverse":
            foot = int(data["action_entry_swing_foot"][action])
            baseline = force_witness(tick, foot, loads, lane["support"]["support_threshold_n"])
        if bounded is None and local.phase[0] == "traverse":
            leg = int(detail["swing_foot"])
            bounded = force_witness(tick, leg, loads, lane["support"]["support_threshold_n"])
            bounded["last_optical_tick"] = detail["target_last_optical_tick"]
            bounded["first_tread_front_m"] = detail["first_tread_front_m"]
            bounded["first_tread_back_m"] = detail["first_tread_back_m"]
    return dict(slot=slot, course=lane["course"], rise_m=lane["rise_m"], going_m=lane["going_m"],
                physical_ordered_first_support=bool(qualified), **{source_key:baseline, replay_key:bounded},
                bounded_entry_release_tick=release, replayed_v2_reasons=dict(reasons))


def force_witness(tick, foot, loads, threshold):
    if foot not in (0, 1) or tick < 20:
        raise ValueError("Invalid transfer source")
    window = loads[tick-20:tick, foot]
    top, weighted_speed = window[:, 1], window[:, 2]
    return dict(tick=tick, foot=("left","right")[foot], qualified=bool(np.all((top >= threshold) & (weighted_speed <= .2*top))),
                min_first_tread_top_n=float(top.min()), bodyweight_threshold_n=threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ordinal", action="store_true")
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.receipt.resolve(), args.model, ordinal=args.ordinal), indent=2, allow_nan=False)+"\n")
