# Author: Codex (IIC)
"""Regularize the stationary policy against changes of view. Encoder and inputs remain unchanged."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tune import export, original


def train(name, base, data, rate):
    torch.manual_seed(220034)
    torch.set_num_threads(4)
    model = original().eval()
    model.load_state_dict(
        torch.load(base + ".pt", map_location="cpu", weights_only=True)["model"]
    )
    ref = copy.deepcopy(model).requires_grad_(False)
    s = torch.from_numpy(np.load("scale.npy").astype("f"))
    u = torch.from_numpy(np.load(data + ".npz")["latent"])

    def anchors(files, stride):
        return torch.from_numpy(
            np.vstack([np.load(f + ".npz")["obs"][::stride] for f in files])
        )

    x = anchors(["support1", "support2", "d5", "demo"], 2)
    g = ref(x)
    assert torch.all(x[:, 48:72] == 0)
    actual = x[::32].clone()
    actual[:, 768:] = u
    walk = anchors(["laglabel1", "pairlabels", "walk_anchors", "m6"], 2)
    w = ref(walk)
    br = anchors(["braking", "mix"], 2)
    bt = ref(br)

    def rms(v):
        return float((v * s).square().mean().sqrt())

    print("n", len(x), len(walk), "USB diff before", rms(ref(actual) - g[::32]))
    opt = torch.optim.Adam(model.parameters(), lr=rate)
    for k in range(1, 1001):
        a = torch.randint(len(x), (256,))
        b = torch.randint(len(walk), (320,))
        c = torch.randint(len(br), (96,))
        sample = x[a].clone()
        # The single USB anchor provides a depth history only, never a joint or support label.
        z = sample[:, 768:]
        z[:192] += torch.rand(192, 1) * (u - z[:192])
        other = x[torch.randint(len(x), (192,)), 768:]
        z[:192] += 0.12 * (other - z[:192]) * torch.randn(192, 1)
        errors = (
            (
                model(torch.cat([sample, walk[b], br[c]]))
                - torch.cat([g[a], w[b], bt[c]])
            )
            * s
        ).split([256, 320, 96])
        loss = sum(t * e.square().mean() for t, e in zip([1.0, 3.0, 1.0], errors))
        loss += 0.000012 * sum(
            (v - h).square().sum() for v, h in zip(model.parameters(), ref.parameters())
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if k in [100, 360, 1000]:
            with torch.no_grad():
                out = name + "_" + str(k)
                if any(Path(out + f).exists() for f in [".pt", ".onnx"]):
                    raise FileExistsError(out)
                err = export(
                    model,
                    out + ".onnx",
                    torch.cat([actual[::5], x[::353], walk[::315]]),
                )
                meta = dict(
                    base=base,
                    source=data,
                    step=k,
                    lr=rate,
                    parity=err,
                    usb=rms(model(actual) - g[::32]),
                    hold=rms(model(x) - g),
                    walking=rms(model(walk) - w),
                    walk_peak=float(((model(walk) - w) * s).abs().max()),
                    brake=rms(model(br) - bt),
                )
                print(out, json.dumps(meta), flush=True)
                torch.save(
                    dict(
                        model=model.state_dict(),
                        config=meta,
                        optim=opt.state_dict(),
                        torch_rng=torch.get_rng_state(),
                    ),
                    out + ".pt",
                )


if __name__ == "__main__":
    train(*sys.argv[1:4], float(sys.argv[4]))
