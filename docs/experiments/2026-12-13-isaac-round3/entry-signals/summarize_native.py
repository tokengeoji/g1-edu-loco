"""Aggregate archived action-level reward audits and strict excursions across distinct updates."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def summarize(directory):
    rows = [json.loads(f.read_text()) for f in sorted(directory.glob("ppo-*.json"))]
    if not rows:
        raise ValueError("No native PPO update audits")
    updates = [r["ppo_update"] for r in rows]
    assert updates == list(range(updates[0], updates[-1]+1))
    assert len(set(r["receipt_sha256"] for r in rows)) == len(rows)
    lanes = [v for r in rows for v in r["lanes"]]
    windows = [w for r in rows for w in r["windows"]]
    successful = [v for v in lanes if v["outcome"]=="complete"]
    for r in rows:
        assert not set(r["safe_slots"]).intersection(w["slot"] for w in r["windows"])
    full = [w for w in windows if w["deferred_ticks"] == 20]
    issuances = [i for w in windows for i in w["applied_target_change_rms_rad"]]
    return dict(ppo_updates=updates, sampled_episodes=len(lanes), sampled_actions=sum(r["actions"] for r in rows),
                accepted_adam_steps=sum(r["accepted_adam_steps"] for r in rows),
                worst_action_term_error={term:max(r["max_action_reward_error"][term] for r in rows)
                                         for term in rows[0]["max_action_reward_error"]},
                worst_episode_mean_return_error=max(abs(r["ppo_mean_return"]-r["reconstructed_mean_return"]) for r in rows),
                lanes_charged_swing=sum(r["lanes_charged_swing"] for r in rows),
                lanes_earning_heel=sum(r["lanes_earning_heel"] for r in rows),
                swing_cost=sum(r["swing_cost"] for r in rows), heel_bonus=sum(r["heel_bonus"] for r in rows),
                response_cost=sum(r["response_cost"] for r in rows),
                lip_impulse_and_early_end_cost=sum(r.get("lip_impulse_and_early_end_cost",0.) for r in rows),
                grace_with_fresh_full_action=sum(w.get("first_fresh_action_held_ticks", 0)>=10 for w in windows),
                direct_or_later_hard_spikes=sum(x.get("hard_immediate_spike_tick") is not None for x in lanes),
                outcomes=dict(Counter(x["outcome"] for x in lanes)),
                sampled_first_contact_collisions=sum(r["first_contact_collisions"] for r in rows),
                strict_safe_sampled=len(successful), grace_starts=len(windows), grace_with_full_40ms=len(full),
                grace_ended_early=len(windows)-len(full),
                grace_ended_on_overbudget=sum(w["counted_impulse_ns"] >= .4 for w in windows),
                full_window_ended_without_forbidden_foot_contact=sum(not w["final_tick_forbidden_foot"] for w in full),
                hard_terminal_causes_after_grace=dict(Counter(w["terminal"] for w in windows)),
                grace_with_new_policy_command=sum(bool(w["issued_action_ticks"]) for w in windows),
                grace_with_changed_target=sum(any(x>1e-8 for x in w["applied_target_change_rms_rad"]) for w in windows),
                grace_new_command_count=len(issuances),
                median_applied_target_change_rms_rad=float(np.median(issuances)) if issuances else None,
                grace_scored_safe=0, receipt_sha256_by_update={r["ppo_update"]:r["receipt_sha256"] for r in rows})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(summarize(args.directory),indent=2,allow_nan=False)+"\n")
