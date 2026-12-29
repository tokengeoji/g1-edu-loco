# Author: Codex (IIC)
"""CPU-only comparison of local PPO means on archived B0 observations. No training."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "evaluation/local_mujoco/milestones/physx"))
from adapt_export import ex, export_residual, read, sha


def check(test, reason):
    if not test:
        raise ValueError(reason)


def inputs(folder):
    raw = folder / "gpu1_b0_timing_stop_20261229.jsonl.gz"
    check(sha(raw) == "da97abee2d109c3dcc20cd65f327ae3aed7ddd15afe6afbca7c3040a32c57f54", "log hash")
    rows = [r for r in map(json.loads, gzip.decompress(raw.read_bytes()).splitlines())
            if r["variant"] == "balanced" and not r["delay"] and r.get("probe") == "depth60"
            and r["index"] <= 12]
    src = folder / "gpu1_b0_60hz_matched_20261229.npz"
    check(sha(src) == "92a388128859914ad51a01386a8a3680f57261e00f38fcb5022ccb68eca61ca7", "input hash")
    with np.load(src, allow_pickle=False) as z:
        samples = dict(z)
    keys = [(s, i) for s in ("UP", "DOWN") for i in range(1, 13)]
    check(len(rows) == len(keys) == len(samples["traces"]), "approach count")
    for (side, i), digest in zip(keys, samples["traces"]):
        row, = (r for r in rows if (r["direction"], r["index"]) == (side, i))
        check(row["evaluation_sha256"] == str(samples["runtime"]), "runtime")
        check(row.get("raw_sha256", "trip-" + str(row.get("trip_tick"))) == digest, "trajectory")
        mask = (samples["direction"] == side) & (samples["index"] == i)
        check(mask.any() and np.array_equal(samples["phase"][mask], np.arange(mask.sum()) * 25), "sampling")
    return samples


def load(root, original, update, net):
    if update == 0:
        path = original
        digest = "8cb6d411c41db75a2263ee070162842b734aed4044499f8f46648480d06cbc34"
    else:
        path = root / "physx/roll_f200bb" / f"update-{346+update:06}.pt"
        meta = read(path.with_suffix(".json"))
        check(meta["local_update"] == update and meta["run_id"] == "local-f200b", "update")
        check(meta["feedback_sha256"] == "0a62c1a38a32abe7eefb167cd937abcc41a1a012cfd8b3e85b826b8872c35241",
              "feedback changed")
        digest = meta["checkpoint_sha256"]
        if not path.exists():
            path = root / "pilots" / f"gpu1_f200b_{update}/after1" / path.name
    check(sha(path) == digest, f"checkpoint {update}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(saved["mean_policy"])
    return digest


def relative(new, old):
    a = torch.cat([p.flatten().double() for p in new.parameters()])
    b = torch.cat([p.flatten().double() for p in old.parameters()])
    return float((a-b).norm() / b.norm())


def rms(delta):
    return float(delta.double().square().mean().sqrt())


@torch.inference_mode()
def measure(root, original, folder):
    torch.set_num_threads(1)
    samples = inputs(folder)
    body, depth, joint, context, goal = (torch.from_numpy(samples[k])
                                         for k in ("body", "depth", "joint", "context", "action"))
    base = ex.StairMeanPolicy().eval()
    net = ex.StairMeanPolicy().eval()
    b0 = load(root, original, 0, base)
    feedback, _, config, model = export_residual.prepare(root / "pilots/gpu1_physxfit_200")
    check(config["base"] == b0 and sha(model / "residual.json") ==
          "e110d8f037a44f4f7c42ba3335a63f955596c9cfd771289eeb775c523dc87b7e", "B0 feedback")
    names = read(model / "action_bounds.json")["names"]
    scale = feedback.scale
    latent = base.encoder(depth)
    ref = base.actor(torch.cat((body, latent), 1))
    target = feedback(ref, joint, context)
    reference_error = float(abs(target - goal).max())
    check(reference_error < 1.e-5, "original B0 ONNX and PyTorch mismatch")
    print("source samples", len(body), "max B0 action error", reference_error, file=sys.stderr)
    for update in range(50, 7501, 50):
        digest = load(root, original, update, net)
        encoded = net.encoder(depth)
        raw = net.actor(torch.cat((body, encoded), 1))
        actor = net.actor(torch.cat((body, latent), 1))
        encoder = base.actor(torch.cat((body, encoded), 1))
        both = feedback(raw, joint, context)
        # Multiplication by the same axis sign leaves every absolute difference unchanged.
        shifts = [(x - target).double() * scale for x in (
            both, feedback(actor, joint, context), feedback(encoder, joint, context))]
        check(all(torch.isfinite(x).all() for x in shifts), "nonfinite action")
        check((both >= feedback.projection[0] - 1.e-5).all()
              and (both <= feedback.projection[1] + 1.e-5).all(), "unbounded action")
        wr = dict(encoder_relative_l2=relative(net.encoder, base.encoder),
                  actor_relative_l2=relative(net.actor, base.actor))
        for side in ("UP", "DOWN"):
            m = samples["direction"] == side
            delta, head, camera = (x[m] for x in shifts)
            cycle_peak = delta.abs().amax(1)
            peak_axis = int(delta.abs().argmax()) % len(names)
            yield dict(update=update, sha256=digest, direction=side, samples=len(delta), **wr,
                       unbounded_rms_rad=rms((raw[m]-ref[m]).double()*scale), rms_rad=rms(delta),
                       actor_only_rms_rad=rms(head), encoder_only_rms_rad=rms(camera),
                       p95_peak_rad=float(torch.quantile(cycle_peak, .95)), max_rad=float(cycle_peak.max()),
                       peak_axis=names[peak_axis], axes_over_005=int((delta.abs()>.05).sum()),
                       onset_rms_rad=rms(delta[samples["phase"][m] == 0]))


if __name__ == "__main__":
    writer = None
    for row in measure(*(Path(arg) for arg in sys.argv[1:])):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
