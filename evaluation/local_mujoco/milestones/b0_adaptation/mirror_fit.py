# Author: Codex (IIC)
"""Fine-tune the existing actor on reflected training observations. No extra inference operations."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tune import export, original


def data(name, base, ref, mirror):
    rows = list(map(json.loads, open(name + ".jsonl")))
    allowed = {"L1", "L2", "L3", "L4", *["P%02d" % k for k in range(1, 11)]}
    assert all(
        r["id"] in allowed and r["clock"] in allowed and r["model"] == base
        for r in rows
    )
    z = np.load(name + ".npz")
    x = torch.from_numpy(z["obs"])
    assert torch.all(x[:, 69] > 0.0)
    standard = ref(x)
    assert (standard - torch.from_numpy(z["mean"])).abs().max() < 0.00004
    # The physical image history was already reflected and re-encoded using the frozen encoder.
    trial = torch.zeros(1, 8, 18, 32).expand(len(x), 8, 18, 32)
    # Keep the reflection cross-check small even for a large set of observations.
    groups = []
    for u in x[:, :768].split(512):
        v, b = mirror.observation(u, trial[: len(u)])
        assert torch.equal(mirror.observation(v, b)[0], u)
        groups.append(v)
    swapped = torch.cat([torch.cat(groups), torch.from_numpy(z["flip"])], dim=1)
    weights = []
    for j, n in z["index"]:
        r = rows[j]
        assert r["idx"] == j and r["entered"]
        weights.extend(
            [(1.0 if r["safe"] else 0.45) * (2.0 if r["di"] == "DOWN" else 0.7)] * n
        )
    assert len(weights) == len(x)
    return x, standard, swapped, torch.tensor(weights)


def fit(tag, base, name, strength, repo):
    sys.path.insert(0, str(Path(repo).resolve()))
    from simulation.isaaclab.stair_symmetry import stair_mirror

    torch.manual_seed(56201)
    torch.set_num_threads(4)
    mirror = stair_mirror("cpu", torch.float32)
    net = original().eval()
    net.load_state_dict(
        torch.load(base + ".pt", map_location="cpu", weights_only=True)["model"]
    )
    ref = copy.deepcopy(net).requires_grad_(False)
    scale = torch.from_numpy(np.load("scale.npy").astype("f"))
    x, w, y, weights = data(name, base, ref, mirror)
    start = ref(y)
    truth = mirror.action(w)
    assert torch.equal(mirror.action(truth), w)

    def rms(d):
        return float((d * scale).square().mean().sqrt())

    def gap(model):
        return rms(model(y) - mirror.action(model(x)))

    print(
        "pair count",
        len(x),
        "original symmetry defect rad",
        gap(ref),
        "per joint",
        np.round(torch.mean(((start - truth) * scale) ** 2, 0).sqrt().numpy(), 4),
    )
    target = start + strength * ((truth - start) * scale).clamp(-0.20, 0.20) / scale

    def anchors(files):
        z = torch.from_numpy(
            np.vstack([np.load(k + ".npz")["obs"][::3] for k in files])
        )
        return z, ref(z)

    z, g = anchors(["demo", "d5", "support1", "braking"])
    walk, prior = anchors(["walk_anchors", "laglabel1", "m6"])
    opt = torch.optim.Adam(net.parameters(), lr=0.000055)
    schedule = torch.multinomial(weights, 1000 * 224, replacement=True).view(-1, 224)
    for k in range(1, 1001):
        i = schedule[k - 1]
        j = torch.randint(len(z), (224,))
        a = torch.randint(len(walk), (128,))
        pred = net(torch.cat((y[i], x[i], z[j], walk[a])))
        goal = torch.cat((target[i], w[i], g[j], prior[a]))
        errors = ((pred - goal) * scale).split((224, 224, 224, 128))
        loss = sum(
            f * e.square().mean() for f, e in zip((1.0, 0.42, 5.0, 0.32), errors)
        )
        loss += 0.000016 * sum(
            (v - b).square().sum() for v, b in zip(net.parameters(), ref.parameters())
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if k in (120, 400, 1000):
            with torch.no_grad():
                out = tag + "_" + str(k)
                if any(Path(out + e).exists() for e in [".onnx", ".pt"]):
                    raise FileExistsError(out)
                err = export(
                    net,
                    out + ".onnx",
                    torch.cat((x[::141], y[::141], z[::250], walk[::315])),
                )
                meta = dict(
                    base=base,
                    data=name,
                    strength=strength,
                    step=k,
                    parity=err,
                    mirror_error=gap(net),
                    stand=rms(net(z) - g),
                    walk=rms(net(walk) - prior),
                    peak=float(((net(walk) - prior) * scale).abs().max()),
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
    fit(*sys.argv[1:4], float(sys.argv[4]), sys.argv[5])
