# Author: Codex (IIC)
"""Offline timing checks on saved PC2 writes. Outputs aggregates only."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

if __package__:
    from .analyze_handoffs import pc, samples, soles
else:
    from analyze_handoffs import pc, samples, soles


def consecutive(values):
    """Compare offsets 0..6 on exactly the same samples in a continuous run."""
    current = np.arange(6, len(values["time"]))
    indices = current[:, None] - np.arange(7)
    gaps = -np.diff(values["time"][indices], axis=1)
    ok = values["written"][indices].all(axis=1) & (abs(gaps-5_000_000) < 2_000_000).all(axis=1)
    return indices[ok]


def residuals(policy, values, indices):
    """Rebuild each candidate with current q, dq and the earlier target and ankle term."""
    order = np.argsort(policy.sdk)
    kp, kd = policy.kp[order], policy.kd[order]
    q, dq = values["q"], values["dq"]
    ankle = policy.sdk[25:]
    feed = np.zeros_like(q)
    feed[:, ankle] = pc.ankle_torque(q[:, ankle], dq[:, ankle], policy.lower[25:], policy.upper[25:])
    target = values["target"]
    sent = values["written"]
    np.testing.assert_allclose((kp*(target-q)-kd*dq+feed)[sent], values["demand_nm"][sent],
                               rtol=0, atol=1.e-8)
    now = indices[:, :1]
    demand = kp*(target[indices]-q[now])-kd*dq[now]+feed[indices]
    return demand[:, :, :15] - values["tau_est"][now, :15]


def stationary_entry(rows, values):
    """First 200 writes only. Never assume old traces without command fields are stationary."""
    j = np.flatnonzero(values["written"])[:200]
    if len(j) != 200 or not (np.diff(j) == 1).all() or np.diff(values["time"][j]).max() > 7_000_000:
        return None
    if any(rows[i].get("command") != "hold" or rows[i].get("speed_m_s") != 0. for i in j):
        return None
    heights = []
    for i in j:
        left, right = soles(values["q"][i], values["wxyz"][i])
        heights.append(abs(left[1]-right[1]))
    return max(heights)


def summary(records, policy):
    errors, heights, timing = [], [], []
    best = Counter()
    for data in records:
        rows, values = data["samples"], samples(data)
        peak = stationary_entry(rows, values)
        if peak is not None:
            heights.append(peak)
        indices = consecutive(values)
        err = residuals(policy, values, indices)
        if not len(err):
            continue
        errors.append(err)
        best[int(np.mean(err**2, axis=(0, 2)).argmin())] += 1
        # First appearance of a new decision in two adjacent writes, paired with
        # the LowState two snapshots later. This is an alignment test, not an ACK.
        for now, _, index in indices[:, :3]:
            stamp = rows[index]["policy_sample_ns"]
            delta = stamp - rows[index-1]["policy_sample_ns"]
            if 5_000_000 <= delta <= 40_000_000:
                write = rows[index]["write_ns"]
                timing.append((write-stamp, rows[now]["low_ns"]-stamp))
    result = dict(sessions=len(records), zero_speed_entries=len(heights),
                  over_5cm=sum(h > .05 for h in heights), over_15cm=sum(h > .15 for h in heights),
                  timing_pairs=len(timing), best_tick_count=dict(best))
    if errors:
        e = np.concatenate(errors)
        result.update(windows=len(e), rmse_nm=np.sqrt(np.mean(e**2, axis=(0, 2))).round(4).tolist(),
                      best_ticks_sdk_0_14=np.mean(e**2, axis=0).argmin(axis=0).tolist())
    if timing:
        quantiles = np.percentile(np.array(timing)*1.e-6, [5, 50, 95], axis=0).round(3)
        result.update(input_to_write_ms=quantiles[:, 0].tolist(), input_to_lowstate_ms=quantiles[:, 1].tolist())
    return result


def analyze(root, policy):
    batches = {"relative_only": [], "anchored": []}
    empty = 0
    for path in sorted(root.rglob("handoff.json")):
        if not path.stat().st_size:
            empty += 1
            continue
        data = json.loads(path.read_text())
        batches["anchored" if data.get("clock_anchor") else "relative_only"].append(data)
    if not any(batches.values()):
        raise ValueError("No nonempty handoff records")
    return dict(empty=empty, **{k: summary(v, policy) for k, v in batches.items() if v})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=pc.BUNDLE)
    args = parser.parse_args()
    layout = pc.JointLayout(pc.bundle(args.bundle))
    pc.check_mapping(layout)
    print(json.dumps(analyze(args.root, layout), indent=2))
