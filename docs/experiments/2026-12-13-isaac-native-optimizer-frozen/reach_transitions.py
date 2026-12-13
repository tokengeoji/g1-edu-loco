"""Compare first physical stair contact within each paired course and seed."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

STATES = ("unreached", "clear", "collision")


def label(lane):
    if lane["first_collision"] and not lane["reached"]:
        raise ValueError("A collision requires a physical first contact")
    if not lane["reached"]:
        return "unreached"
    return "collision" if lane["first_collision"] else "clear"


def summarize(rows):
    transitions = Counter((row["before"], row["after"]) for row in rows)
    both = sum(count for (a,b),count in transitions.items() if "unreached" not in (a,b))
    qualified = Counter((int(r["first_support_clear_before"]), int(r["first_support_clear_after"]))
                        for r in rows if "unreached" not in (r["before"], r["after"]))
    return dict(attempts=len(rows), reached_in_both=both,
                strict_support_clear_when_both_reached={str(a): {str(b):qualified[a,b] for b in (0,1)} for a in (0,1)},
                first_hits_when_both_reached=[sum(transitions["collision", s] for s in STATES[1:]),
                                              sum(transitions[s, "collision"] for s in STATES[1:])],
                transition_counts={a: {b: transitions[a,b] for b in STATES} for a in STATES})


def panel(path):
    data = json.loads(path.read_text())
    receipt = Path(data["receipt"])
    if hashlib.sha256(receipt.read_bytes()).hexdigest() != data["receipt_sha256"]:
        raise ValueError("Changed receipt")
    saved = json.loads(receipt.read_text())
    if saved["dataset"]["sha256"] != data["dataset_sha256"]:
        raise ValueError("Score references a different physics dataset")
    return data


def compare(root, before, after):
    audit = json.loads((root/"matched-audit.json").read_text())
    checked = {p["receipt_sha256"]: p for p in audit["panels"]}
    all_rows = []
    evidence = []
    for seed in (31001,71173):
        a,b = [panel(root/str(seed)/arm/"score.json") for arm in (before, after)]
        if a["seed"] != seed or b["seed"] != seed or len(a["lanes"]) != 75 or len(b["lanes"]) != 75:
            raise ValueError("Incomplete or unpaired benchmark")
        pair = next(p for p in audit["paired_preconditions"] if set(p["arms"]) == {before, after} and p["seed"] == seed)
        if set(pair["identical_initial_lanes"].values()) != {75}:
            raise ValueError("Different initial inputs")
        for index,(x,y) in enumerate(zip(a["lanes"], b["lanes"], strict=True)):
            if x["slot"] != index or any(x[k]!=y[k] for k in ("slot","course","rise_m","going_m")):
                raise ValueError("Changed lane identity or geometry")
            qa, qb = [checked[source["receipt_sha256"]]["rows"][index] for source in (a, b)]
            if qa["slot"] != index or qb["slot"] != index:
                raise ValueError("Per-slot strict support mismatch")
            all_rows.append(dict(seed=seed,slot=index,course=x["course"],before=label(x),after=label(y),
                                 first_support_clear_before=bool(qa["ordered_first_support_clear"]),
                                 first_support_clear_after=bool(qb["ordered_first_support_clear"])))
        evidence.append(dict(seed=seed, receipts=[p["receipt_sha256"] for p in (a,b)],
                             datasets=[p["dataset_sha256"] for p in (a,b)], weights=[p["checkpoint_sha256"] for p in (a,b)]))
    return dict(arms=[before,after], evidence=evidence, all=summarize(all_rows),
                by_course={course:summarize([r for r in all_rows if r["course"]==course])
                           for course in ("up","down","continuous")},
                by_seed={seed:summarize([r for r in all_rows if r["seed"]==seed]) for seed in (31001,71173)},
                lanes=all_rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("output", type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(compare(args.root,args.before,args.after),indent=2)+"\n")
