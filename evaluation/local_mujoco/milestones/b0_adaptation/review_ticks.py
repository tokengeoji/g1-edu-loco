# Author: Codex (IIC)
"""Independent variable-duration support and motor checks. No controller imports."""

import json

import numpy as np


def streak(seconds, active):
    """Per-foot duration, accumulated without resampling or joining gaps."""
    end = np.cumsum(seconds)[:, None]
    return end - np.maximum.accumulate(np.where(active, 0.0, end), axis=0)


def support(dt, loads, n):
    cursor = 0
    feet = []
    skipped = False
    for step in range(1, n + 1):
        active = loads[cursor:, step] >= 0.35
        if not active.size:
            break
        ok = streak(dt[cursor:], active) >= 0.04 - 1.0e-12
        ticks = np.flatnonzero(ok.any(axis=1))
        limit = int(ticks[0]) + 1 if ticks.size else len(active)
        for future in [*range(step + 1, n + 1), 11]:
            if np.any(
                streak(dt[cursor : cursor + limit], loads[cursor : cursor + limit, future] >= 0.35)
                >= 0.04 - 1.0e-12
            ):
                skipped = True
        if not ticks.size:
            break
        i = int(ticks[0])
        feet.append("B" if ok[i].all() else ("L" if ok[i, 0] else "R"))
        cursor += i + 1
    return "".join(feet), cursor, skipped


def reconstruct(meta, contact, steps):
    n = meta["n"] or 10
    up = meta["case"][2] == "UP"
    out = np.zeros((steps, 12, 2))
    names = meta["geoms"]
    feet = np.full(len(meta["bodies"]), -1)
    for j, side in enumerate(["left", "right"]):
        i = meta["bodies"].index(side + "_ankle_roll_link")
        assert i == meta["feet"][j]
        feet[i] = j
    idx, body, geom = contact[:, :3].T.astype(int)
    valid = feet[body] >= 0
    bad = [meta["bodies"][i] for i in np.unique(body[~valid])]
    x, y, z = contact[:, 4:7].T
    top = z - 0.5 * contact[:, 11] * contact[:, 12]
    usable = valid & (contact[:, 10] > 0.0) & (contact[:, 12] >= 0.95) & (abs(y) <= 0.65 + 1e-8)
    surfaces = [("iic_start_flat" if up else "iic_upper_approach", 0, 0.0, 1.0, 0)]
    surfaces += [
        ("iic_tread_%d" % i, i, 1.0 + 0.29 * (i - 1), 1.0 + 0.29 * i, i) for i in range(1, n + 1)
    ]
    surfaces += [("iic_landing", 11, 1.0 + 0.29 * n, 3.5 + 0.29 * n, n)]
    for name, k, a, b, level in surfaces:
        height = 0.18 * (level if up else n - level)
        mask = (
            usable
            & (geom == names.index(name))
            & (x >= a - 1.0e-8)
            & (x <= b + 1.0e-8)
            & (abs(top - height) < 1e-6)
        )
        np.add.at(out[:, k], (idx[mask], feet[body[mask]]), contact[mask, 9])
    return out / meta["weight"], bad


def check(z):
    m = json.loads(str(z["metadata"]))
    r = json.loads(str(z["outcome"]))
    s = z["state"]
    p = z["pose"]
    n = m["n"]
    if not len(s):
        assert not r["passed"]
        return {"ticks": 0, "passed": False}
    clock, dt = s[:, 0], s[:, 1]
    np.testing.assert_allclose(clock, np.cumsum(dt), atol=2.0e-11, rtol=0.0)
    assert np.isfinite(s).all() and np.all((dt > 0.0) & (dt < 0.012))
    q, v, tau, dest, tx, applied, ff = np.split(s[:, 17:220], 7, axis=1)
    q0, v0 = np.split(z["initial"][13:], 2)
    actual = (applied - np.vstack([q0, q[:-1]])) * z["kp"] - np.vstack([v0, v[:-1]]) * z["kd"] + ff
    err = float(np.max(abs(actual - tau)))
    assert err < 1.0e-6, err
    lower = np.maximum(z["lower"], z["urdf"][:, 0])
    upper = np.minimum(z["upper"], z["urdf"][:, 1])
    ranges = {
        "position": np.maximum(q - upper, lower - q),
        "velocity": abs(v) - z["speed"],
        "torque": abs(tau) - z["effort"],
        "target": np.maximum(dest - upper, lower - dest),
        "sent": np.maximum(tx - upper, lower - tx),
        "applied": np.maximum(applied - upper, lower - applied),
    }
    exceed = {
        key: {m["names"][j]: float(x[:, j].max()) for j in np.flatnonzero(np.any(x > 0.0, axis=0))}
        for key, x in ranges.items()
    }
    forces, bad = reconstruct(m, z["contact"], len(s))
    np.testing.assert_allclose(s[:, 220:].reshape(-1, 12, 2), forces, rtol=0.0, atol=1.0e-8)
    result = dict(
        ticks=len(s),
        contact_rows=len(z["contact"]),
        error=err,
        illegal=bad,
        axis=exceed,
        passed=r["passed"],
    )
    if not r["passed"]:
        return result
    assert not any(exceed.values()) and not bad and len(p) == len(s)
    assert s.shape[1] == 244 and np.isfinite(p).all() and np.isfinite(z["contact"]).all()
    target = z["targets"]
    assert np.isfinite(target).all() and np.all(target >= lower) and np.all(target <= upper)
    assert np.all((q0 >= lower) & (q0 <= upper) & (abs(v0) <= z["speed"]))
    assert (abs(s[:, 5]) < 0.65).all()
    assert (abs(p[:, [11, 14]]) < 0.65).all()
    moving = np.flatnonzero(s[:, 3])
    a = moving[0] if len(moving) else len(s)
    stable = (
        (abs(v).max(1) <= 0.30)
        & (np.linalg.norm(p[:, 4:7], axis=1) <= 0.08)
        & (np.linalg.norm(s[:, 11:14], axis=1) <= 0.03)
    )
    contact = forces[:a, 0].min(1)
    assert streak(dt[:a], (stable[:a] & (contact >= 0.35))[:, None])[-1, 0] >= 0.9 - 1.0e-12
    assert streak(dt[:a], (contact < 1.0e-5)[:, None]).max() < 0.04
    assert np.allclose(np.linalg.norm(p[:, :4], axis=1), 1.0, atol=1e-7)
    assert min(1.0 - 2.0 * np.sum(p[:, 1:3] ** 2, axis=1)) >= 0.65
    assert clock[a - 1] >= m["case"][-1] - 1e-10
    if n:
        assert len(moving) and r["ready"]
        order, cursor, skipped = support(dt[a:], forces[a:], n)
        assert not skipped and not r.get("skipped")
        assert len(order) == n and order == r["order"]
        up = 1.0 - 2.0 * np.sum(p[:, 1:3] ** 2, axis=1)
        x = s[:, 4]
        load = forces[:, 11]
        start = np.flatnonzero(
            (np.arange(len(x)) >= cursor + a - 1) & (x >= 1.0 + 0.29 * n) & (load.max(1) >= 0.1)
        )[0]
        c = np.flatnonzero(
            (np.arange(len(x)) >= start)
            & (x >= x[start] + 1.0)
            & (load.max(1) >= 0.1)
            & (up > 0.9)
            & (s[:, 11] > 0.10)
        )
        assert c.size
        active = streak(dt[start:], load[start:] >= 0.35)
        candidates = c[
            np.min(np.maximum.accumulate(active, axis=0)[c - start], axis=1) >= 0.04 - 1.0e-12
        ]
        assert len(candidates) > 0
        last = int(candidates[0])
        assert min(up[start : last + 1]) >= 0.8
        i = np.arange(start, last + 1)
        prev = np.searchsorted(clock, clock[i] - 0.20, side="right") - 1
        assert np.all(x[i[prev >= start]] > x[prev[prev >= start]])
        result.update(order=order, advance=float(x[last] - x[start]))
        if r.get("stopped"):
            assert not s[-1, 3]
            standing = (
                stable & (s[:, 3] == 0) & ((load + forces[:, 1] if n == 1 else load).min(1) >= 0.35)
            )
            assert streak(dt, standing[:, None])[-1, 0] >= 0.9 - 1.0e-12
    return result


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        with np.load(path, allow_pickle=False) as z:
            print(path, check(z))
