# Author: Codex (IIC)
"""Replay the frozen Isaac evaluation from its receipt and episode archive, without a simulator."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import torch

from simulation.isaaclab.stair_command import FORWARD_INTERVALS, OPERATOR_CLOCK_PROTOCOL, verify_archived_commands
from simulation.isaaclab.stair_first_contact import analyze
from simulation.isaaclab.stair_verification import actor_digest


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def summarize(rows):
    hits = [r for r in rows if r["collision_on_first"]]
    clears = [r for r in rows if not r["collision_on_first"]]

    def group(items):
        return dict(n=len(items), median_pre100ms_mean_torso_vx_m_s=float(np.median(
            [r["mean_torso_vx_m_s"] for r in items])) if items else None)

    return dict(attempts=len(rows), collision_on_first=group(hits), cleared_first_contact=group(clears),
                stable_first_support=sum(r["stable_first_support"] for r in rows),
                safe_complete=sum(r["outcome"] == "complete" for r in rows),
                outcomes=dict(Counter(r["outcome"] for r in rows)))


def audit(receipt, checkpoint, update):
    meta = json.loads(receipt.read_text())
    if meta["checkpoint_sha256"] != file_hash(checkpoint) or meta["checkpoint_sha256"] != checkpoint.stem:
        raise ValueError("Checkpoint bytes differ from the evaluation's recorded checkpoint")
    with checkpoint.open("rb") as stream:
        state = torch.load(stream, weights_only=True, map_location="cpu")
        progress = state["progress"]
        if actor_digest(state["mean_policy"]) != meta["behavior_policy_sha256"]:
            raise ValueError("Archived deterministic policy differs from checkpoint actor/encoder")
        if progress["ppo_updates"] != update:
            raise ValueError("Unexpected checkpoint iteration")
    encounters = analyze(receipt)  # checks archived contacts, file hash, simultaneous first-contact events
    dt = meta["physics_dt_s"]
    archive = receipt.parent / meta["dataset"]["path"]
    verify_archived_commands(archive, meta, OPERATOR_CLOCK_PROTOCOL)
    with np.load(archive, allow_pickle=False) as data:
        slots, ticks, velocity = (data[k] for k in ("physics_slot", "physics_accepted_tick", "physics_torso_vel"))
        physics_actions = data["physics_action_tick"]
        action_slots, action_ticks, commands = (data[k] for k in ("action_slot", "action_episode_tick", "action_command"))
        term_names = meta["reward_names"]
        time_rewards = data["action_reward_terms"][:, term_names.index("time_s")]
        ascent, descent = data["physics_ascent_levels"], data["physics_descent_levels"]
        actions = data["action_raw_action"]
        deterministic = np.array_equal(actions, data["action_behavior_mean"])
    if dt != .002 or not deterministic:
        raise ValueError("Expected deterministic mean and 500 Hz physics")
    rows = []
    for lane, first in zip(meta["lanes"], encounters, strict=True):
        slot = lane["slot"]
        tick = first["first_stair_contact_tick"]
        if tick is None:
            raise ValueError(f"No observed contact in baseline lane {slot}")
        window = (slots == slot) & (ticks >= tick - 50) & (ticks < tick)
        if not np.array_equal(ticks[window], np.arange(tick - 50, tick)):
            raise ValueError("Incomplete 100 ms pre-contact window")
        action_tick, = physics_actions[(slots == slot) & (ticks == tick)]
        command, = commands[(action_slots == slot) & (action_ticks == action_tick)]
        which = descent if lane["course"] == "down" else ascent
        supported = bool(np.any(which[slots == slot] >= 1))
        rows.append(dict(slot=slot, course=lane["course"], first_tick=tick, first_s=tick*dt,
                         collision_on_first=bool(first["collision_on_first_stair_contact"]),
                         mean_torso_vx_m_s=float(np.mean(velocity[window, 0], dtype=np.float64)),
                         stable_first_support=supported, outcome=lane["outcome"],
                         forward_command_at_contact_m_s=float(command[0]),
                         episode_time_reward=float(np.sum(time_rewards[action_slots == slot]))))
    grid = {(lane["course"], lane["rise_m"], lane["going_m"]) for lane in meta["lanes"]}
    horizons = {course:sorted({l["course_geometry"]["horizon_s"] for l in meta["lanes"] if l["course"] == course})
                for course in ("up", "down", "continuous")}
    reward = meta["lanes"][0]["course_geometry"]["reward_weights"]
    finish_hold_s = meta["lanes"][0]["course_geometry"]["finish_hold_s"]
    latest_start = FORWARD_INTERVALS[1][0]*dt - finish_hold_s
    time_cost = {c:sorted({round(r["episode_time_reward"],6) for r in rows if r["course"] == c})
                 for c in horizons}
    reset = meta["reset_metadata"]
    riser_d = reset["first_riser_distance_from_torso_m"]
    digest_input = json.dumps([l["initial_state"] for l in meta["lanes"]],
                              separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    return dict(
        update=update, run_id=meta["run_id"], receipt=str(receipt), raw_archive=str(archive), checkpoint=str(checkpoint),
        sha256=dict(checkpoint=meta["checkpoint_sha256"], receipt=file_hash(receipt), archive=meta["dataset"]["sha256"],
                    behavior_policy=meta["behavior_policy_sha256"]),
        seed=meta["seed"], initialization_mode=progress["initialization_mode"],
        checkpoint_actor_encoder_equal_archived_policy=True, optimizer_steps=progress["optimizer_steps"],
        training_transitions=progress["transitions"], deterministic_mean_equal_all_actions=deterministic,
        all_action_commands_verified=True,
        physics_dt_s=dt, initial_states_compact_sorted_json_sha256=sha256(digest_input).hexdigest(),
        unique_course_conditions=len(grid), initial_torso_to_riser_m=[min(riser_d), max(riser_d)],
        accepted_tick_time_convention="tick k ends at k * 0.002 s; velocity average uses k-50,...,k-1; group median across lanes",
        first_contact_definition="Earliest positive load on any tread or the descending departure lip, simultaneous contacts grouped",
        first_contact_time_s=[min(r["first_s"] for r in rows), max(r["first_s"] for r in rows)],
        first_contact_observed=len(rows), forward_command_counts_at_first_contact_m_s=dict(Counter(
            r["forward_command_at_contact_m_s"] for r in rows)),
        all=summarize(rows), by_course={c:summarize([r for r in rows if r["course"] == c]) for c in horizons},
        production_clock=dict(forward_intervals_s=[[a*dt,b*dt] for a,b in FORWARD_INTERVALS],
                              horizon_s=horizons, stable_stop_s=finish_hold_s,
                              latest_stable_stop_start_s_for_standalone_after_stepping=latest_start),
        baseline_reward=dict(safe_finish=reward["finish"], time_per_s=reward["time_s"],
                             failed_trials_time_cost=time_cost,
                             unfinished=reward["unfinished"], hazard=reward["hazard"]),
        last_accepted_termination_s=max(l["accepted_s"] for l in meta["lanes"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--update", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = audit(args.receipt.resolve(), args.checkpoint.resolve(), args.update)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
