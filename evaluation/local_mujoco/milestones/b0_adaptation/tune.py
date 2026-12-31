# Author: Codex (IIC)
"""Constrained offline imitation in the original B0 actor, with fixed encoder and F200."""

import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper
from torch import nn


# Only accept the original U346 export and its action scales from this experiment.
def original():
    expected = {
        "actor0.npz": "500b2471fff7f6d4f6fc03f7b2bea60c1b778dc324d560713efbfdefb9eb4b00",
        "frozen.onnx": "dd8da7fcfbd70cf06b4130ef75239067a8fd438b175ab8eb69b4659ec93fba65",
        "scale.npy": "892e0a5ff46beb453f098021ac9334e5367bba73be9e56810d39746ab0144ad9",
    }
    for name, digest in expected.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Verify B0 input {name}")

    net = nn.Sequential(
        nn.Linear(896, 512),
        nn.ELU(),
        nn.Linear(512, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 29),
    )
    net.load_state_dict({k: torch.as_tensor(v) for k, v in np.load("actor0.npz").items()})
    return net


def export(net, name, obs):
    graph = onnx.load("frozen.onnx")
    del graph.graph.output[1:]
    for t in graph.graph.initializer:
        t.CopyFrom(numpy_helper.from_array(net.state_dict()[t.name].cpu().numpy(), t.name))
    onnx.checker.check_model(graph)
    onnx.save(graph, name)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    rt = ort.InferenceSession(name, options, providers=["CPUExecutionProvider"])
    ref = net(obs).detach().numpy()
    predicted = np.vstack([rt.run(None, {"obs": r[None]})[0] for r in obs.numpy()])
    err = float(np.max(np.abs(ref - predicted)))
    assert err < 1e-5, err
    return err


def fit(args):
    torch.manual_seed(41)
    torch.set_num_threads(4)
    base = original().eval().requires_grad_(False)
    net = copy.deepcopy(base).requires_grad_(True)
    if args.start:
        net.load_state_dict(
            torch.load(args.start + ".pt", map_location="cpu", weights_only=True)["model"]
        )
    parts = [np.load(f + ".npz") for f in args.data]
    training = {"L1", "L2", "L3", "L4", *["P%02d" % i for i in range(1, 11)]}
    for part in parts:
        if "session" in part and not set(part["session"]) <= training:
            raise ValueError("A demonstration came from a reserved recording")
    f = {k: np.concatenate([part[k] for part in parts]) for k in ("obs", "y", "times")}
    x, y = [torch.from_numpy(f[t]) for t in ("obs", "y")]
    assert torch.all(x[:, 48:72] == 0.0) and torch.isfinite(y).all()
    # Check if preserving movement can be achieved by fitting the same network.
    clone = x.clone()
    clock = torch.arange(8)[None, :]
    clone[:, 48:72:3] = (clock >= torch.randint(0, 8, (len(x), 1))) * 0.5
    ref = base(clone)
    w = 1.0 + 4.0 * torch.from_numpy((f["times"] < 0.25).astype("f"))
    prob = w / w.sum()
    s = torch.from_numpy(np.load("scale.npy").astype("f"))
    print("B0 teacher RMSE rad", ((s * (base(x) - y)).square().mean()).sqrt().item())
    print("B0 onnx error", export(base, args.name + "_b0round.onnx", x[:128]))
    if args.walk:
        move = torch.from_numpy(np.load("walk_anchors.npz")["obs"])
        assert torch.all(move[:, 69] == 0.5)
        keep = base(move)

        def deviation():
            with torch.no_grad():
                rad = s * (net(move) - keep)
                print(
                    "movement drift rms",
                    rad.square().mean().sqrt().item(),
                    "max",
                    rad.abs().max().item(),
                )

        deviation()
    if args.brake:
        brake = torch.from_numpy(np.load("braking.npz")["obs"])
        assert torch.all(brake[:, 69] == 0.0)
        ref_stop = base(brake)

        def end_error():
            with torch.no_grad():
                print(
                    "stop policy drift rms",
                    float((s * (net(brake) - ref_stop)).square().mean().sqrt()),
                )

        end_error()
    if args.measured:
        measured = np.load("measured.npz")
        legs = torch.from_numpy(measured["legs"])
        real = torch.from_numpy(measured["obs"])
        goal = torch.from_numpy(measured["y"])
        factor = torch.from_numpy(measured["gain"].astype("f")) / 60.0
        assert set(measured["session"]) == {
            "L1",
            "L2",
            "L3",
            "L4",
            *["P%02d" % i for i in range(1, 11)],
        }
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    for k in range(1, args.steps + 1):
        j = torch.multinomial(prob, 256, replacement=True)
        held = x[j]
        if args.held_depth:
            # A stationary, supported handoff has the same balance label facing either scene.
            # Perturb only the encoder features in the supervised static loss.
            held = held.clone()
            count = round(len(held) * args.held_depth)
            held[:count, 768:] = x[torch.randint(len(x), (count,)), 768:]
        pred, b = net(torch.cat((held, clone[j]))).chunk(2)
        mse = (s * (pred - y[j])).square().mean()
        anchor = (s * (b - ref[j])).square().mean()
        diff = sum((p - q).square().sum() for p, q in zip(net.parameters(), base.parameters()))
        loss = mse + args.anchor * anchor + args.reg * diff
        if args.walk:
            a = torch.randint(len(move), (256,))
            loss = loss + args.walk * (s * (net(move[a]) - keep[a])).square().mean()
        if args.brake:
            b = torch.randint(len(brake), (160,))
            loss = loss + args.brake * (s * (net(brake[b]) - ref_stop[b])).square().mean()
        if args.measured:
            sel = torch.randint(len(real), (96,))
            err = (s * factor * (net(real[sel]) - goal[sel]))[:, legs]
            loss = loss + args.measured * err.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if k in (100, 400, 1200, args.steps):
            with torch.no_grad():
                name = args.name + "_" + str(k)
                err = export(net, name + ".onnx", torch.cat([x[:96], clone[:32]]))
                norm = sum(q.square().sum() for q in base.parameters())
                diff = sum(
                    (p - q).square().sum() for p, q in zip(net.parameters(), base.parameters())
                )

                def rms(pred):
                    return round(float((s * pred).square().mean().sqrt()), 6)

                print(
                    name,
                    "teacher rms rad",
                    rms(net(x) - y),
                    "move rms rad",
                    rms(net(clone) - ref),
                    "rel_drift",
                    float((diff / norm).sqrt()),
                    "export",
                    err,
                )
                if args.walk:
                    deviation()
                if args.brake:
                    end_error()
                torch.save(
                    dict(
                        model=net.state_dict(),
                        optim=opt.state_dict(),
                        step=k,
                        config=vars(args),
                        torch_rng=torch.get_rng_state(),
                    ),
                    name + ".pt",
                )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--anchor", type=float, default=0.2)
    a.add_argument("--reg", type=float, default=1.0e-5)
    a.add_argument("--lr", type=float, default=0.0003)
    a.add_argument("--steps", type=int, default=2400)
    a.add_argument("--data", nargs="+", default=["demo"])
    a.add_argument("--start")
    a.add_argument("--walk", type=float, default=0.0)
    a.add_argument("--brake", type=float, default=0.0)
    a.add_argument("--held-depth", type=float, default=0.0)
    a.add_argument("--measured", type=float, default=0.0)
    args = a.parse_args()
    assert 0.0 <= args.held_depth <= 1.0
    for k in (100, 400, 1200, args.steps):
        if any(Path(f"{args.name}_{k}.{ext}").exists() for ext in ["pt", "onnx"]):
            raise FileExistsError(f"Pick a new name before writing {args.name}_{k}")
    fit(args)
