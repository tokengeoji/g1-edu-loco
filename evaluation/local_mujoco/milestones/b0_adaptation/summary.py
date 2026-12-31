# Author: Codex (IIC)
"""Audit a paired panel against the raw files and publish counts only."""

import hashlib
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from review_ticks import check


def audit(job):
    directory, row = job
    raw = directory / row["file"]
    assert raw.parent == directory and not raw.is_symlink()
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == row["sha256"]
    with np.load(raw, allow_pickle=False) as z:
        outcome = json.loads(str(z["outcome"]))
        assert all(row[k] == v for k, v in outcome.items())
        assert json.loads(str(z["metadata"]))["case"] == row["case"]
        s = z["state"]
        review = check(z)
        assert review["passed"] == row["passed"] and review["ticks"] == len(s)
        assert not row["audit"].get("review_failed", False)
        axis = review.get("axis", {})
        # Stationary metrics are censored at the first rejected interval.
        k = int(np.sum(s[:, 0] <= 1.0 + 1.0e-10))
        peak = shift = 0.0
        if k > 0 and len(z["pose"]):
            a = z["pose"][:k, 16:].reshape(-1, 2, 4, 3)
            peak = float(np.max(abs(np.diff(a[:, :, :, 2].mean(2), axis=1))))
            shift = float(np.linalg.norm(s[:k, 4:6] - z["initial"][:2], axis=1).max())
        row.update(
            audit=review,
            axes=axis,
            diff=peak,
            shift=shift,
            full=bool(len(s) and s[-1, 0] >= 1.0),
            invalid_at=outcome.get("bad", "").split(" · "),
        )
    return row


def summarize(rows, n):
    def counts(key):
        return sum(bool(r.get(key)) for r in rows)

    def counter(values):
        return dict(sorted(Counter(values).items()))

    def point(r):
        return r.get("order", "")[:1] or "none"

    result = {
        k: counts(k)
        for k in (
            "ready",
            "entered",
            "first",
            "recovery",
            "skipped",
            "complete",
            "safe",
            "stopped",
            "passed",
        )
    }
    result.update(
        trials=len(rows),
        ticks=sum(r["audit"]["ticks"] for r in rows),
        contact_points=sum(r["audit"].get("contact_rows", 0) for r in rows),
        failed_before_one_s=len(rows) - counts("full"),
        reasons=counter(r["reason"] for r in rows),
        contact_trials=counter(k for r in rows for k in r["audit"].get("illegal", [])),
        pd_target_rejected_axes=counter(
            r["invalid_at"][1] for r in rows if len(r["invalid_at"]) >= 2 and "PD" in r["reason"]
        ),
        step_support=[sum(len(r.get("order", "")) >= i for r in rows) for i in range(1, n + 1)],
    )
    first = [r for r in rows if r["full"]]
    for k in ("diff", "shift"):
        result["median_first_s_" + k + "_mm"] = (
            float(1000 * np.median([r[k] for r in first])) if first else None
        )
    types = ["position", "velocity", "torque", "target", "sent", "applied"]
    result["joint_max"] = {}
    for key in types:
        joint = {}
        for r in rows:
            for j, value in r["axes"].get(key, {}).items():
                a = joint.setdefault(j, dict(trials=0, excess=0.0))
                a["trials"] += 1
                a["excess"] = max(a["excess"], value)
        result["joint_max"][key] = joint

    def tab(fn):
        return {
            str(x): [
                len(q),
                *[sum(bool(r.get(k)) for r in q) for k in ("entered", "first", "safe")],
            ]
            for x in sorted(set(fn(row) for row in rows))
            if (q := [r for r in rows if fn(r) == x])
        }

    result["by_first_support"] = tab(point)
    result["by_initial_distance_cm"] = tab(
        lambda r: 40 if r["case"][3] < 0.5 else (50 if r["case"][3] < 0.60 else 60)
    )
    result["by_lag_ticks"] = tab(lambda r: r["case"][5])
    return result


def main(directory):
    folder = Path(directory)
    setup = json.loads((folder / "setup.json").read_text())
    a = setup["args"]
    rows = list(map(json.loads, (folder / "outcomes.jsonl").read_text().splitlines()))
    assert len(rows) == len(setup["cases"]) * len(a["models"])
    assert {(r["index"], r["model"]) for r in rows} == {
        (i, m) for i in range(len(setup["cases"])) for m in a["models"]
    }
    for r in rows:
        assert r["case"] == setup["cases"][r["index"]] and r["di"] == r["case"][2]
        assert r["speed"] == a["speed"] and r.get("n", 0) == a["count"]
    with Pool(5) as pool:
        verified = list(pool.imap(audit, [(folder, r) for r in rows], chunksize=2))
    out = dict(
        condition={k: a[k] for k in ["count", "speed", "brake", "reps", "seed", "split", "spread"]},
        actor_sha=setup["actor_sha"],
        models={},
    )
    for m in a["models"]:
        by_dir = {}
        for d in ["UP", "DOWN"]:
            selected = [r for r in verified if r["model"] == m and r["di"] == d]
            by_dir[d] = p = summarize(selected, a["count"])
            print(
                m,
                d,
                len(selected),
                *[
                    p[k]
                    for k in (
                        "ready",
                        "entered",
                        "first",
                        "recovery",
                        "complete",
                        "safe",
                        "stopped",
                        "passed",
                    )
                ],
                p["step_support"],
            )
        out["models"][m] = by_dir
    Path(directory + "_aggregate.json").write_text(
        json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    for d in sys.argv[1:]:
        main(d)
