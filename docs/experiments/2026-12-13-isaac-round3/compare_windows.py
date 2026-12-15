"""Pair strict checkpoint evaluations after the same accepted-update budget."""
import argparse
from collections import Counter
import json
from pathlib import Path


def condition(cell):
    return cell["course"], round(1000 * cell["rise_m"]), round(1000 * cell["going_m"])


def summarize(cells):
    fields = ["reached", "first_collision", "first_stable", "four_ascent", "four_down", "safe", "ascent_first_tread_side_terminal"]
    counts = {key:sum(r[key] for r in cells) for key in fields}
    counts["trials"] = len(cells)
    counts["first_collision_per_trial"] = counts["first_collision"] / len(cells)
    counts["first_collision_given_reached"] = (counts["first_collision"] / counts["reached"]
                                               if counts["reached"] else None)
    counts["failures_and_successes"] = dict(Counter(r["outcome"] for r in cells))
    return counts


def compare(before, after):
    keys = ("start_update", "end_update", "accepted_updates", "sampled_episodes")
    if any(before[key] != after[key] for key in keys):
        raise ValueError("Training windows differ")
    output = {k:before[k] for k in keys}
    output["arms"] = [before["run"], after["run"]]
    output["training"] = {}
    output["fixed"] = {}
    for tag, row in [("control",before),("intervention",after)]:
        output["training"][tag] = {k:row[k] for k in ("optimizer_steps", "collected_transitions", "rejected_ppo_candidates", "sampled_episodes", "sampled_terminal_reasons",
                                                      "collection_wall_s_median", "sampled_mean_return")}
        if len(row["per_update"]) != row["accepted_updates"]:
            raise ValueError("Missing per-update PPO receipts")
    for protocol in ("nominal","v5"):
        a,b = before["fixed"][protocol], after["fixed"][protocol]
        if any(a[key] != b[key] for key in ("seed","command","geometry_commands_sha256","initial_input_hash")):
            raise ValueError(f"Frozen benchmark mismatch at {protocol}")
        cells = [{condition(c):c for c in p["cells"]} for p in (a,b)]
        if len(cells[0]) != 75 or cells[0].keys() != cells[1].keys():
            raise ValueError("Expected matched geometry cells")
        groups = {"all":list(cells[0]), "up_5cm_26cm":[("up",50,260)]}
        for course in ("up","down","continuous"):
            groups[course] = [key for key in cells[0] if key[0] == course]
        panel = {"checkpoint_sha256":[a["checkpoint_sha256"], b["checkpoint_sha256"]],
                 "raw_receipts":[a["receipt_sha256"], b["receipt_sha256"]],
                 "seed":a["seed"], "groups":{}}
        for name, keys in groups.items():
            x,y = ([arm[key] for key in keys] for arm in cells)
            pairs = {}
            for metric in ("first_collision","first_stable","safe"):
                pairs[metric] = dict(control_only=sum(bool(v[metric]) and not w[metric] for v,w in zip(x,y)),
                                     intervention_only=sum(not v[metric] and bool(w[metric]) for v,w in zip(x,y)))
            panel["groups"][name] = dict(control=summarize(x), intervention=summarize(y), discordant_pairs=pairs)
        output["fixed"][protocol] = panel
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control","intervention","output"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    result = compare(json.loads(args.control.read_bytes()),json.loads(args.intervention.read_bytes()))
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
