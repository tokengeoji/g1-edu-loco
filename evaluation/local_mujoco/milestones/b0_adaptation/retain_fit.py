# Author: Codex (IIC)
"""Fit a single B0 actor on simulated handoffs while retaining original B0 trajectories."""

import copy
import json
import sys
from pathlib import Path

import torch
import numpy as np
from tune import original, export


def learn(prefix, mode):
    if not prefix.replace("_", "").isalnum():
        raise ValueError("choose a new prefix in the working directory")
    parent = "mapped1_450"
    # Each experiment uses the same motion and stance observations. The original
    # motion reference never comes from a development or test trajectory.
    plans = {
        "original": (
            "B0",
            1.4,
            [196, 64, 64, 220, 92, 284],
            [4.0, 0.35, 0.45, 1.0, 1.4 * 0.8, 1.4],
            {1: 0.00022, 1201: 0.00009, 2001: 0.000035},
            (400, 1200, 2400),
        ),
        "adapted": (
            parent,
            1.0,
            [220, 96, 96, 248, 92, 284],
            [14.0, 1.0, 1.8, 2.0, 0.18, 1.0],
            {1: 0.00005, 501: 0.000026, 1001: 0.000013},
            (120, 500, 1200),
        ),
        "stance": (
            "cling1_2400",
            2.0,
            [220, 96, 96, 248, 92, 284],
            [35.0, 1.0, 1.5, 1.0, 1.3, 2.0],
            {1: 0.00010, 1101: 0.000044, 1651: 0.000021},
            (300, 1000, 2000),
        ),
    }
    start, ratio, sizes, weights, rates, saves = plans[mode]
    steps = saves[-1]
    torch.set_num_threads(3)
    torch.manual_seed(484914)
    b0 = original().eval().requires_grad_(False)
    net = copy.deepcopy(b0).requires_grad_(True)
    teacher = original().eval().requires_grad_(False)
    teacher.load_state_dict(
        torch.load(parent + ".pt", weights_only=True, map_location="cpu")["model"]
    )
    if start == parent:
        net.load_state_dict(teacher.state_dict())
    elif start != "B0":
        net.load_state_dict(
            torch.load(start + ".pt", weights_only=True, map_location="cpu")["model"]
        )
    scale = torch.from_numpy(np.load("scale.npy").astype("f"))
    allowed = {"L1", "L2", "L3", "L4", *["P%02d" % i for i in range(1, 11)]}

    def observations(key):
        pack = np.load(key + ".npz")
        if "index" in pack:
            rows = list(map(json.loads, Path(key + ".jsonl").read_text().splitlines()))
            for r in rows:
                assert r["id"] in allowed and r["clock"] in allowed
        return torch.from_numpy(pack["obs"])

    home = observations("neutral_nom")
    moving = home[:, 69] > 0.0
    stay = observations("support1")
    brake = observations("braking")
    walk = observations("laglabel2")
    walk_first = walk[walk[:, 48] == 0.0]
    assert len(home[~moving]) == 1600 and stay[:, 69].eq(0).all()
    assert brake[:, 69].eq(0).all() and walk[:, 69].gt(0).all()
    # All targets are actor means, before the same unchanged feedback and bounds.
    samples = [stay, brake, walk_first, walk, home[~moving], home[moving]]
    groups = [
        (x, teacher(x) if j < 4 else b0(x), sizes[j], weights[j])
        for j, x in enumerate(samples)
    ]
    print("sets", [(len(a), n, w) for a, y, n, w in groups], flush=True)

    def rms(q):
        return float((scale * q).square().mean().sqrt())

    base_power = float(sum(a.square().sum() for a in b0.parameters()))
    holdout = observations("walk_anchors")
    keep = b0(holdout)
    opt = torch.optim.Adam(net.parameters(), lr=rates[1])
    for step in range(1, steps + 1):
        if step in rates:
            opt.param_groups[0]["lr"] = rates[step]
        xx = []
        yy = []
        for x, y, n, w in groups:
            idx = torch.randint(len(x), (n,))
            xx.append(x[idx])
            yy.append(y[idx])
        err = ((net(torch.cat(xx)) - torch.cat(yy)) * scale).split(
            [n for x, y, n, w in groups]
        )
        loss = sum(e.square().mean() * v[3] for e, v in zip(err, groups))
        loss = loss + 2.0e-5 * sum(
            (a - b).square().sum() for a, b in zip(net.parameters(), b0.parameters())
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in saves:
            name = prefix + "_" + str(step)
            if any(Path(name + ext).exists() for ext in (".pt", ".onnx")):
                raise FileExistsError(name)
            with torch.no_grad():
                err = export(
                    net, name + ".onnx", torch.cat([x[::391] for x, y, n, w in groups])
                )
                power = float(
                    sum(
                        (a - b).square().sum()
                        for a, b in zip(net.parameters(), b0.parameters())
                    )
                )
                meta = dict(
                    step=step,
                    base=start,
                    teacher=parent,
                    retention=ratio,
                    parity=err,
                    errors=[rms(net(x) - y) for x, y, n, w in groups],
                    original_walk_rms=rms(net(holdout) - keep),
                    original_walk_peak=float(abs((net(holdout) - keep) * scale).max()),
                    rel_weights=(power / base_power) ** 0.5,
                )
                torch.save(
                    dict(
                        model=net.state_dict(),
                        optim=opt.state_dict(),
                        config=meta,
                        torch_rng=torch.get_rng_state(),
                    ),
                    name + ".pt",
                )
                print(name, json.dumps(meta), flush=True)


if __name__ == "__main__":
    learn(*sys.argv[1:])
