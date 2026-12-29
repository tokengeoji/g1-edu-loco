# Author: Codex (IIC)
"""Verify the published paired results from the two private, compressed trial logs."""
from collections import Counter
import gzip
import hashlib
import json
from math import comb
from pathlib import Path
import sys


def check(condition, why):
    if not condition:
        raise ValueError(why)


def read(folder, name, digest):
    data = (folder / ("gpu1_b0_" + name + "_20261229.jsonl.gz")).read_bytes()
    check(hashlib.sha256(data).hexdigest() == digest, name)
    return list(map(json.loads, gzip.decompress(data).splitlines()))


def pairs(a, b):
    check(len(a) == len(b) == 100, "missing starts")
    fields = ("direction", "index", "initial_m", "y", "seed", "event_m", "event_tick",
              "hold_tick", "dwell", "switch_tick", "switch_m", "min_load", "speed_norm",
              "omega_norm", "foot_gap_m")
    totals = Counter()
    for i, (prev, new) in enumerate(zip(a, b), 1):
        check(prev["index"] == i and all(prev[k] == new[k] for k in fields), "unmatched approach")
        totals[("neither", "gained", "lost", "both")[2 * prev["safe"] + new["safe"]]] += 1
    n = totals["lost"] + totals["gained"]
    m = min(totals["lost"], totals["gained"])
    totals["mcnemar_p"] = min(1., 2. * sum(comb(n, i) for i in range(m + 1)) / (2**n))
    return dict(totals)


def verify(folder):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "simulation/teleop"))
    from entry_report import stopped_report
    result = json.loads(Path(__file__).with_suffix(".json").read_text())
    old = read(folder, "stop_v3", "f0fd33b4fe01d4ec01ef702d11d2c1a07154b072d4e5b6197155aece331ef610")
    new = read(folder, "timing_stop", "da97abee2d109c3dcc20cd65f327ae3aed7ddd15afe6afbca7c3040a32c57f54")
    check(len(old) == 4600 and len(new) == 2800, "log sizes")
    check(json.loads(json.dumps(stopped_report(new))) == result["diagnostics"], "new diagnostics")
    groups = {}
    for rows, key in ((old, "controls_sha256"), (new, "evaluation_sha256")):
        for r in rows:
            check(r["evaluation_sha256"] == result[key], "different controller or judge")
            if r["panel"] not in (0, 304) or r["speed"] != .50 or r["jitter"] or r["stamped"]:
                continue
            if r.get("probe", "none") not in ("none", "depth60"):
                continue
            camera = r.get("probe") == "depth60"
            if camera:
                ages = {int(k): v for k, v in r["image_age_ms"].items()}
                n = sum(ages.values())
                check(ages == Counter((20, 20, 25, 30, 30)[i % 5] for i in range(n)), "frame ages")
            label = (r["panel"], r["delay"], camera, r["direction"], r["variant"])
            groups.setdefault(label, []).append(r)
    check(len(groups) == 40, "unexpected conditions")
    for g in groups.values():
        g.sort(key=lambda r: r["index"])
    for name, panel, lag, cam in (("fixed", 0, False, False), ("hold304", 304, False, False),
                                  ("isolag", 0, True, False), ("camera60", 0, False, True),
                                  ("delay60", 0, True, True)):
        for direction in ("UP", "DOWN"):
            for mode in ("balanced", "hip_only", "ankle_only", "settled"):
                test = groups[panel, lag, cam, direction, mode]
                stats = dict(n=len(test), ordinary=sum(x["ordinary"] for x in test),
                             safe=sum(x["safe"] for x in test),
                             vs_balanced=pairs(groups[panel, lag, cam, direction, "balanced"], test))
                if cam:
                    stats["vs50"] = pairs(groups[panel, lag, False, direction, mode], test)
                if mode == "settled":
                    for part in ("hip", "ankle"):
                        stats["vs_" + part] = pairs(groups[panel, lag, cam, direction, part + "_only"], test)
                check(stats == result["paired"][name][direction][mode], (name, direction, mode))
    print("Verified 2800 new trials and 1200 archived controls in 40 groups.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
