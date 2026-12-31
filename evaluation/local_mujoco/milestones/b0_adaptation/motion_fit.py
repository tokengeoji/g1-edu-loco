# Author: Codex (IIC)
"""Supervised phase adaptation with the original features and gait references."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tune import export, original

LEGS = [11, 12, 15, 16, 19, 20, 23, 24, 25, 26, 27, 28]


def adjacent(data, lengths):
    x = data["obs"]
    lengths = np.array(lengths, dtype=int)
    assert np.all(lengths > 1) and lengths.sum() == len(x)
    ok = np.ones(len(x), bool)
    ok[lengths.cumsum() - 1] = False
    if "times" in data:
        dt = np.diff(data["times"], append=-1.0)
        ok &= (dt >= 0.010) & (dt <= 0.034)
    i = np.nonzero(ok)[0]
    assert np.all(x[i, 69] > 0.0) and np.all(x[i, 69] == x[i + 1, 69])
    return torch.from_numpy(x[i]), torch.from_numpy(x[i + 1])


def fit(tag, name, advance, steps):
    for k in [200, 600, 1200, steps]:
        if any(Path(f"{tag}_{k}.{ext}").exists() for ext in ["pt", "onnx"]):
            raise FileExistsError(f"Pick a new prefix to preserve {tag}_{k}")
    torch.manual_seed(313185)
    torch.set_num_threads(4)
    learner = original().eval()
    learner.load_state_dict(
        torch.load(name + ".pt", map_location="cpu", weights_only=True)["model"]
    )
    teacher = copy.deepcopy(learner).requires_grad_(False)
    b0 = original().eval().requires_grad_(False)
    s = torch.from_numpy(np.load("scale.npy").astype("f"))
    fixed = np.load("walk_anchors.npz")
    ga = np.load("m5.npz")
    recording_ids = {"L1", "L2", "L3", "L4", *["P%02d" % i for i in range(1, 11)]}
    with Path("m5.jsonl").open() as f:
        entries = list(map(json.loads, f))
    assert all(r["id"] in recording_ids and r["clock"] in recording_ids for r in entries)
    assert all(entries[i]["entered"] and entries[i]["job"] == i for i in ga["index"][:, 0])
    pairs = [adjacent(ga, ga["index"][:, 1]), adjacent(fixed, fixed["lengths"])]
    zero = torch.from_numpy(
        np.vstack(
            [np.load(k + ".npz")["obs"][::3] for k in ["d5", "braking", "mix", "multi", "demo"]]
        )
    )
    assert torch.all(zero[:, 69] == 0.0)
    rest = teacher(zero)
    transitions = []
    factor = torch.zeros(29)
    factor[LEGS] = advance
    for x, y in pairs:
        assert torch.all(x[:, 69] == y[:, 69])
        jump = teacher(y) - teacher(x)
        # Robust offline targets, with no additional online limit or sensor.
        reference = teacher(x)
        target = reference + torch.clamp(factor * jump * s, -0.16, 0.16) / s
        transitions.append((x, target))
    move = pairs[1][0]
    origin = b0(move)
    opt = torch.optim.Adam(learner.parameters(), lr=0.000070)
    for k in range(1, steps + 1):
        samples = []
        goals = []
        for count, (x, target) in zip([256, 192], transitions):
            idx = torch.randint(len(x), (count,))
            samples.append(x[idx])
            goals.append(target[idx])
        a = torch.randint(len(zero), (256,))
        samples.append(zero[a])
        goals.append(rest[a])
        move_err, hold_err = (s * (learner(torch.cat(samples)) - torch.cat(goals))).split(
            [448, 256]
        )
        reg = sum(
            (u - v).square().sum() for u, v in zip(learner.parameters(), teacher.parameters())
        )
        loss = move_err.square().mean() + 4.0 * hold_err.square().mean() + 1.0e-5 * reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if k in [200, 600, 1200, steps]:
            with torch.no_grad():
                base_error = (learner(move) - origin) * s
                hold = ((learner(zero) - rest) * s).square().mean().sqrt().item()
                phase = ((learner(move) - transitions[1][1]) * s).square().mean().sqrt().item()
                checkpoint = tag + "_" + str(k)
                parity = export(learner, checkpoint + ".onnx", torch.cat((move[::37], zero[::206])))
                meta = dict(
                    teacher=name,
                    advance=advance,
                    step=k,
                    parity=parity,
                    anchor_rms=base_error.square().mean().sqrt().item(),
                    hold_rms=hold,
                    target_rms=phase,
                    anchor_peak=base_error.abs().max().item(),
                )
                print(checkpoint, json.dumps(meta))
                torch.save(
                    dict(
                        config=meta,
                        model=learner.state_dict(),
                        optim=opt.state_dict(),
                        torch_rng=torch.get_rng_state(),
                    ),
                    checkpoint + ".pt",
                )


if __name__ == "__main__":
    fit(sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))
