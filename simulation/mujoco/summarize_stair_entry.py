# Author: Codex (IIC)
"""Summarize first-contact exposure and safety from saved results; no simulator required."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def summarize(panel):
    meta = json.loads((panel / "parameters.json").read_text())
    cfg = meta["config"]
    expected = {(course, rise, depth, mode) for course in cfg["courses"] for rise in cfg["heights"]
                for depth in cfg["depths"] for mode in cfg["modes"]}
    if len(expected) != meta["cases"]:
        raise ValueError("Repeated or inconsistent conditions in the panel manifest")
    counts, seen, starts = defaultdict(Counter), set(), {}
    for path in sorted(panel.glob("*/result.json")):
        trial = json.loads(path.read_text())
        key = trial["course"], trial["rise"], trial["depth"], trial["mode"]
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicate trial {key}")
        seen.add(key)
        if starts.setdefault(key[:3], trial["initial_state_sha256"]) != trial["initial_state_sha256"]:
            raise ValueError(f"Unmatched starting state for {key[:3]}")
        score = trial["score"]
        terminal = score["terminal"]
        if terminal is None or terminal["cause"] != score["strict"]["outcome"]:
            raise ValueError(f"Missing safety decision for {key}")
        first = score["first_stair_contact"]
        support = score["first_stable_tread_support"]
        observed = bool(first and first["tick"] <= terminal["tick"])
        switched = trial["switch"] is not None
        for group in (trial["mode"], f"{trial['mode']}/{trial['course']}"):
            c = counts[group]
            c.update(attempts=1, switched=int(switched),
                     switched_before_failure=int(switched and terminal["phase"] == "stair"),
                     strict_observed_first=int(observed),
                     strict_collision_on_first=int(observed and score["collision_on_first_stair_contact"]),
                     strict_first_stable_support=int(bool(support and support["tick"] < terminal["tick"])),
                     safe_complete=int(score["safe_complete"]), diagnostic_observed_first=int(first is not None),
                     diagnostic_collision_on_first=int(score["collision_on_first_stair_contact"]))
            c["outcome_" + terminal["cause"]] += 1
    return dict(expected=len(expected), recorded=len(seen), complete=seen == expected,
                checkpoint_sha256=meta["sha256"], missing=sorted(expected - seen), groups=counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.panel), indent=2, allow_nan=False))
