# Author: Codex (IIC)
"""Imitate simulated recovery demonstrations in the original actor coordinates."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tune import export, original


def prepare(prefix):
    teach = list(map(json.loads, open(prefix + ".jsonl")))
    z = np.load(prefix + ".npz")
    pick = {}
    obs = z["obs"]
    delta = z["delta"]
    split = z["index"][:, 1].cumsum()
    assert len(obs) == split[-1] == len(delta)
    pool = list(map(json.loads, open("step_pairs.jsonl")))
    allow = {"L1", "L2", "L3", "L4", *["P%02d" % j for j in range(1, 11)]}
    assert all(r["id"] in allow and r["clock"] in allow for r in pool)
    for (i, n), t in zip(z["index"], split):
        r = teach[i]
        j = r["index"]
        assert (
            pool[j].get("early")
            and pool[j + 1]["recovery"]
            and r["recovery"]
            and not r["skipped"]
        )
        assert pool[j]["id"] == r["id"] and r["tag"].startswith("q")
        score = (r["reason"] == "end", len(r["order"]), -abs(n - 29))
        if j not in pick or score > pick[j][0]:
            pick[j] = (score, np.arange(t - n, t))
    ix = np.concatenate([v[1] for v in pick.values()])
    print("trajectories", len(pick), "frames", len(ix))
    pairs = np.load("step_pairs.npz")
    ok = np.repeat(
        [bool(pool[i]["recovery"]) for i in pairs["index"][:, 0]], pairs["index"][:, 1]
    )
    return [torch.from_numpy(a) for a in (obs[ix], delta[ix], pairs["obs"][ok])]


def fit(tag, start, prefix, fraction):
    torch.manual_seed(821016)
    torch.set_num_threads(4)
    net = original().eval()
    net.load_state_dict(
        torch.load(start + ".pt", map_location="cpu", weights_only=True)["model"]
    )
    ref = copy.deepcopy(net).requires_grad_(False)
    x, d, good = prepare(prefix)
    s = torch.from_numpy(np.load("scale.npy").astype("f"))
    y = ref(x) + fraction * d / s
    anchors = [(good, 128)]
    for files, num in [
        (["braking", "d5", "demo", "multi", "mix"], 240),
        (["m5", "walk_anchors", "edge0"], 256),
    ]:
        v = torch.from_numpy(
            np.vstack([np.load(k + ".npz")["obs"][::3] for k in files])
        )
        anchors.append((v, num))
    blocks = [(x, y, 256)] + [(v, ref(v), n) for v, n in anchors]
    opt = torch.optim.Adam(net.parameters(), lr=0.00007)
    for k in range(1, 1201):
        xs = []
        ys = []
        ns = []
        for obs, label, n in blocks:
            i = torch.randint(len(obs), (n,))
            xs.append(obs[i])
            ys.append(label[i])
            ns.append(n)
        errors = ((net(torch.cat(xs)) - torch.cat(ys)) * s).split(ns)
        loss = sum(a * e.square().mean() for a, e in zip([1.0, 0.65, 3.0, 1.1], errors))
        loss = loss + 0.000015 * sum(
            (a - b).square().sum() for a, b in zip(net.parameters(), ref.parameters())
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if k in (120, 450, 1200):
            with torch.no_grad():
                label = tag + "_" + str(k)
                if Path(label + ".pt").exists() or Path(label + ".onnx").exists():
                    raise FileExistsError(label)

                def rms(q):
                    return float((s * q).square().mean().sqrt())

                error = export(
                    net,
                    label + ".onnx",
                    torch.cat([x[::19], blocks[2][0][::200], blocks[3][0][::148]]),
                )
                meta = dict(
                    base=start,
                    inputs=prefix,
                    fraction=fraction,
                    step=k,
                    parity=error,
                    shift=rms(y - ref(x)),
                    errors=[rms(net(v) - g) for v, g, _ in blocks],
                )
                print(label, json.dumps(meta))
                torch.save(
                    dict(
                        model=net.state_dict(),
                        optim=opt.state_dict(),
                        torch_rng=torch.get_rng_state(),
                        config=meta,
                    ),
                    label + ".pt",
                )


if __name__ == "__main__":
    fit(*sys.argv[1:4], float(sys.argv[4]))
