# Author: Codex (IIC)
"""Force-weighted horizontal offsets on step ten and on the co-planar landing."""

from pathlib import Path
import json
import sys
import hashlib
import numpy as np
from review_ticks import streak, reconstruct


def measure(folder, tag):
    folder = Path(folder)
    result = []
    for row in map(json.loads, open(folder / "outcomes.jsonl")):
        if row["model"] != tag or row["di"] != "DOWN" or not row["complete"]:
            continue
        raw = folder / row["file"]
        assert (
            raw.parent == folder
            and hashlib.sha256(raw.read_bytes()).hexdigest() == row["sha256"]
        )
        with np.load(raw, allow_pickle=False) as z:
            state = z["state"]
            meta = json.loads(str(z["metadata"]))
            c = z["contact"]
            dt = state[:, 1]
            p = z["pose"]
            loads, _ = reconstruct(meta, c, len(state))
            assert np.allclose(loads, state[:, 220:].reshape(-1, 12, 2), atol=1.0e-8)
            dwell = streak(dt, loads[:, 11] >= 0.35)
            frames = np.flatnonzero((dwell >= 0.04 - 1.0e-12).any(1))
            if not len(frames):
                continue
            idx = frames[0]
            foot = int(np.argmax(dwell[idx]))
            k = idx
            while k > 0 and loads[k - 1, 11, foot] >= 0.35:
                k -= 1
            ctr = c[
                (c[:, 0] == k)
                & (c[:, 1] == meta["feet"][foot])
                & (c[:, 2] == meta["geoms"].index("iic_landing"))
                & (c[:, 12] >= 0.95)
                & (c[:, 9] > 0.0)
            ]
            assert len(ctr) > 0 and k > 0
            x = p[k - 1, 16:].reshape(2, 4, 3)[foot, :, 0]
            hi = streak(dt, loads[:, 10] >= 0.35).max(axis=0)
            result.append(
                dict(
                    index=row["index"],
                    safe=row["safe"],
                    skipped=row["skipped"],
                    order=row["order"],
                    foot="LR"[foot],
                    rear=float(x.min() - 3.9),
                    toe=float(x.max() - 3.9),
                    mean=float(x.mean() - 3.9),
                    cop=float(np.average(ctr[:, 4], weights=ctr[:, 9]) - 3.9),
                    time=float(state[k, 0] - dt[k]),
                    max_streak=float(hi.max()),
                    vx=float(state[k - 1, 11]),
                    tenth_force=float(loads[k, 10, foot]),
                )
            )
    assert result
    for safe in [False, True]:
        a = [v for v in result if v["safe"] == safe]
        if a:
            print(
                safe,
                len(a),
                "right",
                sum(v["foot"] == "R" for v in a),
                "all rear on flat",
                sum(v["rear"] >= 0.0 for v in a),
            )
            print(
                "rear,front,center,cop,vx,duration",
                np.round(
                    np.percentile(
                        [
                            [
                                x[k]
                                for k in (
                                    "rear",
                                    "toe",
                                    "mean",
                                    "cop",
                                    "vx",
                                    "max_streak",
                                )
                            ]
                            for x in a
                        ],
                        [0, 50, 100],
                        axis=0,
                    ),
                    5,
                ),
            )
    assert tag.replace("_", "").isalnum()
    with open(folder.name + "_" + tag + "_flat.json", "x") as out:
        json.dump(result, out, allow_nan=False)


if __name__ == "__main__":
    measure(*sys.argv[1:])
