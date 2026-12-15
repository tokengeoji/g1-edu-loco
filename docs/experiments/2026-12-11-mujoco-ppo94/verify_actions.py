# Author: Codex (IIC)
"""Compare each closed-loop action to the original frozen mean policy on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model.stair_network import StairMeanPolicy

def check(checkpoint):
    base = Path(__file__).resolve().parent
    export = json.loads((base / "model/export.json").read_text())
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if export["sha256"] != digest:
        raise ValueError("Checkpoint hash differs from exported graph source")
    net = StairMeanPolicy().eval()
    torch.set_num_threads(1)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["mean_policy"], strict=True)
    runs = {}
    for episode in sorted((base / "episodes").iterdir()):
        with np.load(episode / "policy_steps.npz") as p:
            body, depth, saved, embed = [p[name] for name in ("body_history", "encoder_input", "action", "embedding")]
        with torch.inference_mode():
            actions, features = [], []
            for b,d in zip(body,depth):
                z = net.encoder(torch.from_numpy(d[None]))
                features.append(z[0].numpy())
                actions.append(net.actor(torch.cat((torch.from_numpy(b[None]),z), dim=1))[0].numpy())
        aerr, zerr = np.abs(np.stack(actions)-saved), np.abs(np.stack(features)-embed)
        np.testing.assert_allclose(actions, saved, rtol=2e-5, atol=1e-5)
        np.testing.assert_allclose(features, embed, rtol=2e-5, atol=1e-5)
        runs[episode.name] = dict(inferences=len(body), action_max_abs=float(aerr.max()),
                                  encoder_max_abs=float(zerr.max()), action_mean_abs=float(aerr.mean()))
    return dict(source_sha256=digest, backend="PyTorch CPU against MuJoCo rollout ONNX Runtime CPU", runs=runs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    result = check(parser.parse_args().checkpoint)
    (Path(__file__).resolve().parent/"action-parity.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))
