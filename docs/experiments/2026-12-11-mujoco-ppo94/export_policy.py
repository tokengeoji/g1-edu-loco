# Author: Codex (IIC)
import argparse
import hashlib
import json
from pathlib import Path

import torch
from model.stair_network import StairMeanPolicy

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    sha = digest(args.checkpoint)
    assert sha == "d3ff2485a6536d42f3f699e02b16f4abbe5d37eb8231e5ac0fed4e6655637633"
    torch.set_num_threads(1)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net = StairMeanPolicy().eval()
    net.load_state_dict(ck["mean_policy"], strict=True)
    out = Path(__file__).resolve().parent / "model"
    weights = {}
    for label, module, dims in (("encoder", net.encoder, (1, 8, 18, 32)), ("actor", net.actor, (1, 896))):
        target = out / (label + ".onnx")
        torch.onnx.export(module, torch.zeros(dims), target, input_names=["obs"], output_names=["output"],
                          opset_version=13, do_constant_folding=True)
        weights[target.name] = digest(target)
    (out / "export.json").write_text(json.dumps(dict(checkpoint=args.checkpoint.name,sha256=sha,
        torch=torch.__version__,progress=ck["progress"],files=weights,policy="frozen deterministic mean"),
        indent=2)+"\n")
