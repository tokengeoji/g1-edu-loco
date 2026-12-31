# Author: Codex (IIC)
"""Offline sensitivity estimate from SDK writes. Never use the fits as measured motor gains."""

import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "simulation/teleop"))

TRAIN = ("L1", "L2", "L3", "L4", *(f"P{j:02}" for j in range(1, 11)))
DEV = ("L5", "P11", "P12")


def read_records(folder):
    with (folder / "00_Reports/raw_manifest.csv").open(encoding="utf-8-sig") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["original_path"].endswith("handoff.json") and int(r["bytes"])
        ]
    late = old = 0
    seen = set()
    for row in sorted(rows, key=lambda r: r["mtime_utc"]):
        path = (folder / row["download"]).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Unexpected archive path")
        with zipfile.ZipFile(path) as archive:
            raw = archive.read(row["original_path"])
        digest = hashlib.sha256(raw).hexdigest()
        if (
            digest in seen
            or len(raw) != int(row["bytes"])
            or (row.get("sha256") and row["sha256"] != digest)
        ):
            raise ValueError("Duplicate or inconsistent handoff")
        seen.add(digest)
        record = json.loads(raw)
        if "clock_anchor" in record:
            late += 1
            key = f"L{late}"
        else:
            old += 1
            key = f"P{old:02}"
        if key in TRAIN + DEV:
            yield key, record
    if (late, old) != (7, 15):
        raise ValueError("Check the frozen recording split")


def signals(record, hw):
    from stop_balance import ankle_torque

    if record["order"] != "sdk" or record["clock"] != "monotonic_ns":
        raise ValueError("Unexpected timing or joint order")
    rows = record["samples"]

    def data(name):
        return np.array([r.get(name, [np.nan] * 29) for r in rows], float)

    q, v, estimate, target, demand = map(
        data, ("q", "dq", "tau_est", "target", "demand_nm")
    )
    kp, kd = hw["kp"], hw["kd"]
    axes = [4, 10, 5, 11]
    if list(hw["joints"][axes]) != [
        s + "_ankle_" + k + "_joint"
        for k in ("pitch", "roll")
        for s in ("left", "right")
    ]:
        raise ValueError("Unexpected ankle axes")
    ff = np.zeros_like(q)
    ff[:, axes] = ankle_torque(
        q[:, axes], v[:, axes], hw["low"][axes], hw["high"][axes]
    )
    written = np.array(["write_ns" in r for r in rows])
    np.testing.assert_allclose(
        (kp * (target - q) - kd * v + ff)[written],
        demand[written],
        atol=1.0e-8,
        rtol=0.0,
    )
    stamps = np.array([r["sample_ns"] for r in rows])
    windows = np.arange(6, len(rows))[:, None] - np.arange(7)
    ok = written[windows].all(1) & (
        np.abs(-np.diff(stamps[windows]) - 5_000_000) < 2_000_000
    ).all(1)
    windows = windows[ok]
    now, old = windows[:, 0], windows[:, 2]
    aligned = kp * (target[windows] - q[now, None]) - kd * v[now, None] + ff[windows]
    err = aligned[:, :, :15] - estimate[now, None, :15]
    if not len(now) or np.mean(err**2, axis=(0, 2)).argmin() != 2:
        raise ValueError("Recheck the timing assumption")
    moving = np.array([rows[k].get("command") == "forward" for k in old])
    return np.stack(
        (kp * (target[old] - q[now]), -kd * v[now], ff[old], estimate[now]), axis=2
    ), moving


def compare(records, axes):
    def stack(keys):
        arr, mode = map(np.concatenate, zip(*(records[k] for k in keys)))
        return arr[:, axes].reshape(-1, 4), np.repeat(mode, len(axes))

    def fit(keys):
        a, _ = stack(keys)
        return np.linalg.lstsq(a[:, :2], a[:, 3] - a[:, :3].sum(1), rcond=None)[0] + 1.0

    gains = fit(TRAIN)

    def score(keys):
        a, moving = stack(keys)
        prediction = a[:, :2] @ gains + a[:, 2]
        errors = np.stack([a[:, :3].sum(1), prediction], axis=1) - a[:, 3:]

        def rms(a):
            return np.mean(a**2, axis=0) ** 0.5

        return dict(
            windows=len(a) // len(axes),
            rmse=rms(errors).tolist(),
            forward_windows=int(moving.sum()) // len(axes),
            forward_rmse=rms(errors[moving]).tolist() if moving.any() else None,
        )

    bounds = [fit([r for r in TRAIN if r != omit]) for omit in TRAIN]
    return dict(
        factors=gains.tolist(),
        leave_one_record_out=np.percentile(bounds, [0, 100], axis=0).tolist(),
        train=score(TRAIN),
        dev=score(DEV),
        improved_dev_records=sum(
            int(a > b) for a, b in (score([k])["rmse"] for k in DEV)
        ),
    )


def report(folder, hw):
    records = {name: signals(r, hw) for name, r in read_records(folder)}
    if set(records) != set(TRAIN + DEV):
        raise ValueError("Incomplete split")
    return {
        k: compare(records, v) for k, v in {"pitch": [4, 10], "roll": [5, 11]}.items()
    }


if __name__ == "__main__":
    with np.load(sys.argv[2], allow_pickle=False) as hw:
        print(json.dumps(report(Path(sys.argv[1]), hw), indent=2, allow_nan=False))
