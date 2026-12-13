"""Compare frozen stair encounters at the same seed, command protocol and lane geometry."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-13-isaac-native-optimizer-frozen"))
from reach_transitions import label, panel, summarize


def compare(before, after):
    a, b = panel(before), panel(after)
    if (a["seed"], a["command"], a["trials"]) != (b["seed"], b["command"], 75):
        raise ValueError("Different seed, protocol or trial population")
    rows = []
    for first, second in zip(a["cells"], b["cells"], strict=True):
        if any(first[k] != second[k] for k in ("slot","course","rise_m","going_m")):
            raise ValueError("Changed trial geometry or slot")
        rows.append(dict(course=first["course"],before=label(first),after=label(second),
                         first_support_clear_before=first["first_stable"],first_support_clear_after=second["first_stable"]))
    return dict(arms=[before.name,after.name], seed=a["seed"], command=a["command"],
                receipts=[a["receipt_sha256"], b["receipt_sha256"]],
                initial_policy_input_hash_identical=a["initial_input_hash"] == b["initial_input_hash"],
                total=summarize(rows), by_course={k:summarize([r for r in rows if r["course"]==k]) for k in a["by_course"]})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("child", type=int)
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    result={mode:compare(HERE / f"{mode}-318.json", HERE / f"{mode}-{args.child}.json") for mode in ("nominal","v5")}
    args.output.write_text(json.dumps(result,indent=2)+"\n")
