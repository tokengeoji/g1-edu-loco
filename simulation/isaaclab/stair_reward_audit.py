# Author: Codex (IIC)
"""Audit earned rewards, stop commands, and loaded-foot slip from a sealed Isaac rollout."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from simulation.isaaclab.stair_command import ARRIVAL_PROTOCOL, OPERATOR_CLOCK_PROTOCOL, operator_clock_command


def longest_fast_slip(fast, speeds, dt):
    longest_time = largest_distance = 0.
    for mask, values in zip(fast.T, speeds.T):
        edges = np.diff(np.r_[False, mask, False].astype(np.int8))
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            longest_time = max(longest_time, (end - start) * dt)
            largest_distance = max(largest_distance, float(values[start:end].sum() * dt))
    return longest_time, largest_distance


def audit(receipt_path):
    receipt = json.loads(receipt_path.read_text())
    dataset = receipt_path.parent / receipt["dataset"]["path"]
    with dataset.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != receipt["dataset"]["sha256"]:
            raise ValueError("Episode data checksum differs from its receipt")
    if receipt["status"] != "recorded" or not receipt["lanes"]:
        raise ValueError("Expected a sealed, populated rollout")
    with np.load(dataset, allow_pickle=False) as data:
        foot_load = data["physics_foot_surface_load"].sum(axis=2, dtype=np.float64)
        features = receipt["foot_surface_load_features"]
        load = foot_load[:, :, features.index("top_normal_n")]
        weighted = foot_load[:, :, features.index("top_normal_times_slip_n_m_s")]
        speed = np.divide(weighted, load, out=np.zeros_like(load), where=load > 0)
        if not np.isfinite(speed).all() or (speed < 0).any():
            raise ValueError("Invalid foot contact speeds")
        physics_slot, physics_ticks = data["physics_slot"], data["physics_accepted_tick"]
        action_slot, action_ticks = data["action_slot"], data["action_episode_tick"]
        commands, terms = data["action_command"], data["action_reward_terms"]
        accepted = data["action_accepted_tick"]
        up, down = data["physics_ascent_levels"], data["physics_descent_levels"]
        crossed = data["physics_upper_crossed"]
        names = receipt["reward_names"]
        dt = receipt["physics_dt_s"]
        lanes = []
        for lane in receipt["lanes"]:
            slot = lane["slot"]
            physics, actions = physics_slot == slot, action_slot == slot
            if not np.array_equal(physics_ticks[physics], np.arange(1, lane["accepted_ticks"] + 1)):
                raise ValueError(f"Missing or unordered accepted ticks for lane {slot}")
            cfg, support = lane["course_geometry"], lane["support"]
            weights = cfg["reward_weights"]
            threshold = float(support["support_threshold_n"])
            loaded_speed = np.where(load[physics] >= threshold, speed[physics], 0.)
            distance = float(loaded_speed.sum() * dt)
            fast = loaded_speed > cfg["support_max_tangential_speed_m_s"]
            longest_s, largest_m = longest_fast_slip(fast, loaded_speed, dt)
            charged = dict(zip(names, terms[actions].sum(axis=0, dtype=np.float64)))
            # The whole-flight reward is paid once for each flight, and approach
            # pays only a new maximum. This catches repeated partial-credit loops.
            flights = 2 if lane["course"] == "continuous" else 1
            ceilings = dict(approach=weights["approach"], support=flights * weights["support"],
                            platform=weights["platform"] if flights == 2 else 0.)
            findings = [f"{key}_exceeded" for key, limit in ceilings.items() if charged[key] > limit + 1e-5]
            if abs(charged["loaded_slip_m"] - weights["loaded_slip_m"] * distance) > 1e-5:
                findings.append("slip_penalty_mismatch")
            # Check the *time* at which the actor received each increment
            # against the accepted 500 Hz support history, including rejected actions.
            total_steps = int(cfg["geometry"]["step_count"])
            eligible_descent = crossed[physics] if flights == 2 else 1
            earned = (up[physics] + down[physics] * eligible_descent) / total_steps
            scored = np.cumsum(terms[actions, names.index("support")], dtype=np.float64)
            lookup = np.r_[0., earned][accepted[actions]]
            if not np.allclose(scored, lookup * weights["support"], atol=1e-5, rtol=0):
                findings.append("unearned_ordered_support")
            platform = np.cumsum(terms[actions, names.index("platform")], dtype=np.float64)
            if not np.allclose(platform, weights["platform"] * np.r_[0., crossed[physics]][accepted[actions]],
                               atol=1e-5, rtol=0):
                findings.append("unearned_platform_credit")
            completed = lane["outcome"] == "complete"
            if abs(charged["finish"] - (weights["finish"] if completed else 0.)) > 1e-5:
                findings.append("finish_credit_mismatch")
            command = commands[actions]
            protocol = cfg.get("command_protocol", ARRIVAL_PROTOCOL)
            if protocol == OPERATOR_CLOCK_PROTOCOL:
                if dt != .002:
                    raise ValueError("Unexpected operator command clock")
                expected = np.asarray([operator_clock_command(t) for t in action_ticks[actions]]).reshape(-1, 3)
            elif protocol == ARRIVAL_PROTOCOL:
                seconds = action_ticks[actions] * dt
                moving = seconds >= cfg["command_start_s"]
                if support["landing_first_reached_s"] is not None:
                    moving &= seconds < support["landing_first_reached_s"]
                expected = np.zeros_like(command)
                expected[:, 0] = moving * cfg["speed_m_s"]
            else:
                raise ValueError(f"Unknown archived command protocol {protocol!r}")
            if not np.allclose(command, expected, rtol=0, atol=1e-6):
                findings.append("unexpected_command_cue")
            lanes.append(dict(slot=slot, course=lane["course"], rise_m=lane["rise_m"], going_m=lane["going_m"],
                              outcome=lane["outcome"], loaded_slip_m=distance, peak_loaded_speed_m_s=float(loaded_speed.max(initial=0)),
                              longest_fast_slip_s=longest_s, largest_continuous_fast_slip_m=largest_m,
                              fast_slip_foot_seconds=float(fast.sum() * dt), findings=findings))
    return dict(run_id=receipt["run_id"], checkpoint_sha256=receipt["checkpoint_sha256"], episodes=len(lanes),
                outcomes=dict(Counter(r["outcome"] for r in lanes)), episodes_with_fast_loaded_slip=sum(r["fast_slip_foot_seconds"] > 0 for r in lanes),
                completes_without_loaded_overspeed=sum(r["outcome"] == "complete" and r["fast_slip_foot_seconds"] == 0 for r in lanes),
                max_continuous_fast_slip_m=max(r["largest_continuous_fast_slip_m"] for r in lanes),
                max_loaded_slip_per_episode_m=max(r["loaded_slip_m"] for r in lanes),
                episodes_with_audit_findings=sum(bool(r["findings"]) for r in lanes), lanes=lanes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.receipt), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
