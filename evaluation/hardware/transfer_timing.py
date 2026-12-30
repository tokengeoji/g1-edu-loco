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


def brake_alignment(policy, values, indices):
    """Follow each active ankle term for four samples after the same write."""
    # Seven consecutive writes, with two before the command and four after it.
    # Include only active axes. Do not select a different sample set for each lag.
    ids = policy.sdk[25:]
    send = indices[:, 4, None]
    q, dq = values["q"], values["dq"]
    ff = pc.ankle_torque(q[send, ids], dq[send, ids], policy.lower[25:], policy.upper[25:])
    row, col = np.nonzero(abs(ff) > 1.e-8)
    start, axis = send[row], ids[col, None]
    at = start + np.arange(5)
    velocity = dq[at, axis]
    pd = (policy.kp[25:][col, None]*(values["target"][start, axis]-q[at, axis])
          - policy.kd[25:][col, None]*velocity)
    error = pd - values["tau_est"][at, axis]
    term = ff[row, col, None]
    return np.stack((term*velocity, error, error+term), axis=2)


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


def slew_windows(rows, values, policy):
    """Bound each leg and waist slew interval from adjacent accepted writes."""
    sent = values["written"]
    dt = np.diff(values["time"])
    rate = policy.speed[np.argsort(policy.sdk)[:15]]
    for j in np.flatnonzero(sent[1:] & sent[:-1] & (abs(dt - pc.PERIOD_NS) < 2_000_000)) + 1:
        prev, row = rows[j-1], rows[j]
        # The worker records write_ns just before it sets last_accepted_at.
        upper = min(pc.PERIOD_NS, row["sample_ns"] - prev["write_ns"])
        delta = abs(values["target"][j, :15] - values["target"][j-1, :15])
        lower = np.max(delta / rate) * 1.e9
        forward = (row.get("command") == "forward" and
                   row["policy_sample_ns"] != prev["policy_sample_ns"])
        yield row["write_ns"] - prev["write_ns"], lower, upper, row.get("slew_ns", np.nan), forward


def slew_stats(windows):
    period, lower, upper, actual, forward = np.asarray(windows).T
    f = forward.astype(bool)
    known = np.isfinite(actual)
    error = (lower > upper+1) | (known & ((lower > actual+1) | (actual > upper+1)))

    def median_ms(x):
        return round(float(np.median(x))*1.e-6, 4)

    limits = dict(pairs=len(period), write_median_ms=median_ms(period), upper_median_ms=median_ms(upper),
                  recorded=int(known.sum()), inconsistent=int(error.sum()))
    if known.any():
        limits["recorded_median_ms"] = median_ms(actual[known])
    if f.any():
        limits.update(forward_changes=int(f.sum()),
                      forward_near_upper=int(np.sum(f & ~error & (upper-lower <= 100_000))),
                      forward_lower_median_ms=median_ms(lower[f]), forward_upper_median_ms=median_ms(upper[f]))
    return limits


def summary(records, policy):
    errors, heights, timing, brakes, slew = [], [], [], [], []
    best = Counter()
    for data in records:
        rows, values = data["samples"], samples(data)
        slew.extend(slew_windows(rows, values, policy))
        peak = stationary_entry(rows, values)
        if peak is not None:
            heights.append(peak)
        indices = consecutive(values)
        err = residuals(policy, values, indices)
        if not len(err):
            continue
        errors.append(err)
        brakes.append(brake_alignment(policy, values, indices))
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
    if slew:
        result["slew"] = slew_stats(slew)
    if errors:
        e = np.concatenate(errors)
        result.update(windows=len(e), rmse_nm=np.sqrt(np.mean(e**2, axis=(0, 2))).round(4).tolist(),
                      best_ticks_sdk_0_14=np.mean(e**2, axis=0).argmin(axis=0).tolist())
        b = np.concatenate(brakes)
        if len(b):
            rmse = np.sqrt(np.mean(b[:, :, 1:]**2, axis=0)).round(4)
            result["ankle"] = dict(active_axis_samples=len(b), offsets=[0, 1, 2, 3, 4],
                                   same_direction=(b[:, :, 0] > 0.).sum(axis=0).tolist(),
                                   pd_rmse_nm=rmse[:, 0].tolist(),
                                   pd_plus_feedforward_rmse_nm=rmse[:, 1].tolist())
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
