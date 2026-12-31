# Author: Codex (IIC)
"""Learn time alignment in B0 weights. Inputs at inference have no knowledge of future samples."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tune import export, original


def fit(tag, base, data, strength):
    if not 0.0 < strength <= 1.0:
        raise ValueError(strength)
    torch.manual_seed(144530)
    torch.set_num_threads(4)
    s = torch.from_numpy(np.load("scale.npy").astype("f"))
    b0 = original().requires_grad_(False)
    model = original().eval()
    model.load_state_dict(
        torch.load(base + ".pt", map_location="cpu", weights_only=True)["model"]
    )
    ref = copy.deepcopy(model).requires_grad_(False)
    rows = list(map(json.loads, open(data + ".jsonl")))
    z = np.load(data + ".npz")
    train = {"L1", "L2", "L3", "L4", *["P%02d" % q for q in range(1, 11)]}
    assert all(
        r["id"] in train and r["clock"] in train and r["model"] == base for r in rows
    )
    x, y = [torch.from_numpy(z[key]) for key in ["obs", "mean"]]
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    weights = []
    for j, n in z["index"]:
        r = rows[j]
        assert r["index"] == j and not r["skipped"] and r["entered"] and r["kept"] == n
        value = (1.8 if r["safe"] else 0.65) * (1.4 if r["di"] == "DOWN" else 1.0)
        weights.extend([value] * n)
    assert len(weights) == len(x) and torch.all(x[:, 69] > 0.0)
    src = ref(x)
    mask = torch.zeros(29)
    for i in [11, 15, 19, 23, 25, 27]:
        mask[i : i + 2] = 1.0
    wanted = src + strength * mask * ((y - src) * s).clamp(-0.16, 0.16) / s
    anchor = []
    for files, n in [
        (["demo", "d5", "braking", "support1"], 256),
        (["walk_anchors", "m6", "pairlabels"], 192),
    ]:
        v = torch.from_numpy(
            np.vstack([np.load(k + ".npz")["obs"][::3] for k in files])
        )
        anchor.append((v, ref(v), n))
    fixed = torch.from_numpy(np.load("walk_anchors.npz")["obs"])

    def rms(q):
        return float((s * q).square().mean().sqrt())

    norm = float(sum(a.square().sum() for a in b0.parameters()))
    print(
        "training",
        len(x),
        len(z["index"]),
        np.round(np.percentile(z["age"] * 1000, [5, 50, 95]), 2),
        "ms",
        "original error",
        rms(src - y),
        "budgeted change",
        rms(wanted - src),
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.000065)
    ids = torch.multinomial(torch.tensor(weights), 1200 * 320, replacement=True).view(
        1200, -1
    )
    for step in range(1, 1201):
        i = ids[step - 1]
        samples = [x[i]]
        targets = [wanted[i]]
        for v, g, n in anchor:
            j = torch.randint(len(v), (n,))
            samples.append(v[j])
            targets.append(g[j])
        err = ((model(torch.cat(samples)) - torch.cat(targets)) * s).split(
            [320, 256, 192]
        )
        loss = sum(w * e.square().mean() for w, e in zip([1.0, 3.8, 0.45], err))
        loss = loss + 1.5e-5 * sum(
            (a - b).square().sum() for a, b in zip(model.parameters(), ref.parameters())
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in [150, 450, 1200]:
            out = tag + "_" + str(step)
            if any(Path(out + ext).exists() for ext in (".onnx", ".pt")):
                raise FileExistsError(out)
            with torch.no_grad():
                parity = export(
                    model,
                    out + ".onnx",
                    torch.cat([x[::183], fixed[::97], anchor[0][0][::355]]),
                )
                power = float(
                    sum(
                        (a - b).square().sum()
                        for a, b in zip(model.parameters(), b0.parameters())
                    )
                )
                w = (model(fixed) - b0(fixed)) * s
                meta = dict(
                    step=step,
                    base=base,
                    data=data,
                    strength=strength,
                    parity=parity,
                    lag_error=rms(model(x) - y),
                    fit=rms(model(x) - wanted),
                    retained=[rms(model(a) - b) for a, b, _ in anchor],
                    walk_rms=float(w.square().mean().sqrt()),
                    walk_peak=float(w.abs().max()),
                    rel_weights=(power / norm) ** 0.5,
                )
                print(out, json.dumps(meta), flush=True)
                torch.save(
                    dict(
                        model=model.state_dict(),
                        optim=opt.state_dict(),
                        config=meta,
                        torch_rng=torch.get_rng_state(),
                    ),
                    out + ".pt",
                )


if __name__ == "__main__":
    fit(*sys.argv[1:4], float(sys.argv[4]))
