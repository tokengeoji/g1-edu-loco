# Author: Codex (IIC)
"""Recheck private B0 handoff rollouts using the existing independent geometry judge."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from support_geometry import validate
from verify_ticks import require


def confirm(z):
    """A provisional arrival still needs all ten top faces and the flat walk."""
    record = json.loads(str(z["record"]))
    if record["reason"] != "landing":
        return False
    state = z["state"]
    require(state.shape == (record["accepted"], 187) and len(state) == len(z["pose"]),
            "missing ticks")
    require(np.isfinite(state).all(), "nonfinite trajectory")
    check = validate(z)
    return bool(check["geometry"] and check["landing"] and not check["contact"]
                and state[-1, 7] > .1 and z["pose"][-1, 3] > .9)


def review(paths):
    """Count each tested controller and direction separately, including early exits."""
    seen = set()
    result = {}
    for path in paths:
        with zipfile.ZipFile(path) as stream:
            for line in stream.read("SHA256SUMS.txt").decode().splitlines():
                digest, name = line.split()
                data = stream.read(name)
                require(hashlib.sha256(data).hexdigest() == digest, name)
                with np.load(io.BytesIO(data), allow_pickle=False) as z:
                    r = json.loads(str(z["record"]))
                    key = r["group"], r["index"]
                    require(key not in seen, "duplicate rollout")
                    seen.add(key)
                    # Earlier arrival-only batches varied one additional parameter.
                    axis = {"hist": "mode", "robust": "margin", "latpanel": "lat"}.get(r["group"])
                    variant = r["params"][axis] if axis else None
                    label = (r["group"], r["di"], bool(r["ramp"]), tuple(r["spec"]), variant)
                    counts = result.setdefault(label, Counter())
                    counts["episodes"] += 1
                    counts["provisional"] += int(r["reason"] == "landing")
                    counts["confirmed"] += int(confirm(z))
    return [dict(group=k[0], direction=k[1], entry_blend=k[2], coefficients=k[3], variant=k[4], **v)
            for k, v in sorted(result.items())]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("전환 모의시험 ZIP 경로 필요")
    print(json.dumps(review(map(Path, sys.argv[1:])), indent=2))
