# Author: Codex (IIC)
"""Check that a matched delay experiment changed only the forward observation or command lag."""

import json
from pathlib import Path
import sys
import numpy as np
from collections import Counter, defaultdict


def rows(d):
    return [json.loads(x) for x in (d / "outcomes.jsonl").read_text().splitlines()]


def compare(d):
    groups = defaultdict(list)
    result = {}
    for r in rows(d):
        groups[(r["model"], r["index"] // 6)].append(r)
    for (m, i), a in groups.items():
        assert sum(int(r["entered"]) for r in a) == 6
        assert len(a) == 6 and len({tuple(r["case"]) for r in a}) == 1
        assert all(r["case"][5] == 2 for r in a)
        a.sort(key=lambda t: t["scenario"])
        setup = ((True, 2), (False, 0), (True, 0), (False, 2), (True, 1), (True, 3))
        pre = None
        for j, r in enumerate(a):
            assert (r["sensor_age"], r["walk_lag"]) == setup[j] and j == r["scenario"]
            with np.load(d / r["file"], allow_pickle=False) as f:
                t = f["state"]
                assert len(t) == r["audit"]["ticks"]
                on = np.flatnonzero(t[:, 3])
                assert len(on) > 0
                cut = on[0]
                assert cut >= 3
                if pre is None:
                    pre = t[:cut]
                else:
                    np.testing.assert_array_equal(pre, t[:cut])
                sent = t[:, 133:162]
                applied = t[:, 162:191]
                lag = r["walk_lag"]
                idx = np.where(
                    t[:, 3] > 0, np.arange(len(t)) - lag, np.arange(len(t)) - 2
                )
                np.testing.assert_array_equal(applied[2:], sent[idx[2:]])
        status = result.setdefault(m, {}).setdefault(a[0]["di"], [])
        status.append(a)
    out = {}
    for model, sides in result.items():
        out[model] = {}
        for di, data in sides.items():
            info = out[model][di] = []
            for j, part in enumerate(zip(*data)):
                poses = {
                    k: sum(r["safe"] for r in part if r["id"] == k)
                    for k in sorted(set(r["id"] for r in part))
                }
                first = part[0]
                detail = dict(
                    age=first["sensor_age"],
                    act_ticks=first["walk_lag"],
                    trials=len(part),
                    reach=sum(bool(r["first"]) for r in part),
                    entered=sum(r["entered"] for r in part),
                    common_with_reference=sum(
                        int(a[0]["safe"] and a[j]["safe"]) for a in data
                    ),
                    safe=sum(r["safe"] for r in part),
                    normal=sum(r["complete"] for r in part),
                    by_posture=list(poses.values()),
                    reasons=Counter(r["reason"] for r in part),
                    treads=[
                        sum(len(r["order"]) >= i for r in part) for i in range(1, 11)
                    ],
                )
                print(
                    model,
                    di,
                    j,
                    *[
                        detail[k]
                        for k in (
                            "reach",
                            "normal",
                            "safe",
                            "common_with_reference",
                            "by_posture",
                        )
                    ],
                )
                info.append(detail)
    with open(d.name + "_delay.json", "x") as f:
        json.dump(out, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
