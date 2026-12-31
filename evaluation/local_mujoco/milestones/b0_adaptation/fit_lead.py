# Author: Codex (IIC)
"""Refit only the original actor's leg outputs using adjacent training observations."""

from pathlib import Path

import numpy as np
import torch

from tune import export, original


def refit(model, out, gains):
    if len(gains) != 6:
        raise ValueError("Expected six paired leg coefficients")
    if Path(out + ".pt").exists() or Path(out + ".onnx").exists():
        raise FileExistsError(out)
    net = original().eval().requires_grad_(False)
    net.load_state_dict(torch.load(model + ".pt", weights_only=True, map_location="cpu")["model"])
    data = np.load("walk_anchors.npz")
    x = torch.from_numpy(data["obs"])
    assert data["lengths"].sum() == len(x)
    # Exclude the last sample in each walk before forming adjacent pairs.
    valid = np.ones(len(x), bool)
    valid[data["lengths"].cumsum() - 1] = False
    i = np.flatnonzero(valid)
    assert (x[:, 69] == 0.5).all()
    y = net(x).numpy().astype(float)
    delta = y[i + 1] - y[i]
    sets = ["demo", "d1", "d2", "d4", "multi", "crouch", "braking"]
    rest = torch.from_numpy(np.vstack([np.load(k + ".npz")["obs"][::7] for k in sets]))
    assert (rest[:, 69] == 0.0).all()

    def features(obs):
        return np.column_stack([net[:6](obs).numpy(), np.ones(len(obs))])

    h, z = features(x[i]), features(rest)
    gram = h.T @ h / len(h) + 12.0 * z.T @ z / len(z) + np.eye(h.shape[1])
    change = np.linalg.solve(gram, h.T @ delta / len(h)).T.astype("f")
    scales = np.zeros(29, dtype="f")
    for j, gain in zip((11, 15, 19, 23, 25, 27), gains):
        scales[j : j + 2] = gain
    w = np.column_stack([net[6].weight.numpy(), net[6].bias.numpy()])
    update = scales[:, None] * change
    if np.linalg.norm(update) > 0.100001 * np.linalg.norm(w):
        raise ValueError("Change exceeds the last-layer budget")
    after = torch.from_numpy(w + update)
    net[6].weight.copy_(after[:, :-1])
    net[6].bias.copy_(after[:, -1])
    error = export(net, out + ".onnx", x[::45])
    torch.save(dict(base=model, model=net.state_dict(), params=gains), out + ".pt")
    print(out, "max actor error", error)


if __name__ == "__main__":
    refit("stop_1200", "stop_1200_lead", [0.55] * 6)
