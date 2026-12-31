# Author: Codex (IIC)
"""Fit a standstill target for staggered feet and preserve motion on the previous actor."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tune import export, original


def teacher(prefix):
    z = np.load(prefix + ".npz")
    rows = list(map(json.loads, open(prefix + ".jsonl")))
    allowed = {"L1", "L2", "L3", "L4", *["P%02d" % i for i in range(1, 11)]}
    assert all(r["id"] in allowed and r["clock"] in allowed for r in rows)
    w = []
    for i, n in z["index"]:
        r = rows[i]
        if r["source"] == "demo":
            assert r["passed"]
        weight = (1.5 if r["id"] == "L3" else 1.0) * (
            1.0 if r["source"] == "demo" else 0.52
        )
        w.extend([weight] * n)
    obs, y, t = z["obs"], z["y"], z["times"]
    assert len(obs) == len(w) == len(y) and np.all(obs[:, 48:72] == 0.0)
    return [
        torch.from_numpy(a)
        for a in (obs, y, np.asarray(w, dtype="f") * (1.0 + (t < 0.25)).astype("f"))
    ]


def train(name, start, prefix, alpha):
    torch.manual_seed(5844131)
    torch.set_num_threads(4)
    net = original().eval()
    net.load_state_dict(
        torch.load(start + ".pt", map_location="cpu", weights_only=True)["model"]
    )
    ref = copy.deepcopy(net).requires_grad_(False)
    s = torch.from_numpy(np.load("scale.npy").astype("f"))
    x, y, w = teacher(prefix)
    z = ref(x)
    target = z + alpha * ((y - z) * s).clamp(-0.32, 0.32) / s
    anchors = []
    for files in [
        ["braking", "mix", "multi"],
        ["m6", "walk_anchors", "step_pairs", "pairlabels"],
    ]:
        a = torch.from_numpy(
            np.vstack([np.load(k + ".npz")["obs"][::2] for k in files])
        )
        anchors.append((a, ref(a)))
    schedule = torch.multinomial(w, 1600 * 256, replacement=True).reshape(-1, 256)
    opt = torch.optim.Adam(net.parameters(), lr=0.000085)

    def rms(q):
        return float((s * q).square().mean().sqrt())

    for k in range(1, 1601):
        j = schedule[k - 1]
        a = x[j].clone()
        a[:64, 768:] = x[torch.randint(len(x), (64,)), 768:]
        parts = [a]
        labels = [target[j]]
        for (v, g), num in zip(anchors, [128, 320]):
            i = torch.randint(len(v), (num,))
            parts.append(v[i])
            labels.append(g[i])
        errs = ((net(torch.cat(parts)) - torch.cat(labels)) * s).split([256, 128, 320])
        loss = sum(h * u.square().mean() for h, u in zip([1.0, 0.4, 3.0], errs))
        loss = loss + 0.000012 * sum(
            (u - v).square().sum() for u, v in zip(net.parameters(), ref.parameters())
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if k in [200, 600, 1600]:
            with torch.no_grad():
                out = name + "_" + str(k)
                if Path(out + ".pt").exists() or Path(out + ".onnx").exists():
                    raise FileExistsError(out)
                err = export(
                    net, out + ".onnx", torch.cat((x[::225], anchors[-1][0][::315]))
                )
                drift = (net(anchors[1][0]) - anchors[1][1]) * s
                meta = dict(
                    start=start,
                    dataset=prefix,
                    alpha=alpha,
                    step=k,
                    parity=err,
                    before=rms(z - y),
                    after=rms(net(x) - y),
                    fit=rms(net(x) - target),
                    retained=[rms(net(c) - d) for c, d in anchors],
                    peak_rad=float(drift.abs().max()),
                )
                print(out, json.dumps(meta), flush=True)
                torch.save(
                    dict(
                        model=net.state_dict(),
                        optim=opt.state_dict(),
                        config=meta,
                        torch_rng=torch.get_rng_state(),
                    ),
                    out + ".pt",
                )


if __name__ == "__main__":
    train(*sys.argv[1:4], float(sys.argv[4]))
