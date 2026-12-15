"""Restore a prepared continuation onto CUDA in a separate process and compare every tensor."""

import argparse
import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path

import torch


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, (dict, OrderedDict)):
        return type(value)((key, cpu(item)) for key, item in value.items())
    if isinstance(value, list):
        return [cpu(item) for item in value]
    return value


def check(path):
    sys.path.insert(0, str(path / "source"))
    from simulation.isaaclab.stair_material_phase import verify_state
    from simulation.isaaclab.stair_train import StairMeanPolicy, make_critic

    training = path / "training"
    parent = training / "layout-parent.pt"
    manifest = json.loads((training / "manifest.json").read_bytes())
    argv = manifest["argv"]
    with parent.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert digest == manifest["layout_phase"]["parent_sha256"]
    saved = torch.load(parent, map_location="cpu", weights_only=True)
    gpu = torch.device("cuda:0")
    net = StairMeanPolicy(Path(argv[argv.index("--model") + 1])).to(gpu)
    critic = make_critic(gpu)
    log_std = torch.nn.Parameter(saved["log_std"].to(gpu))
    net.load_state_dict(saved["mean_policy"], strict=True)
    critic.load_state_dict(saved["critic"], strict=True)
    adam = torch.optim.Adam([*net.parameters(), *critic.parameters(), log_std])
    adam.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["torch_rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"], device=gpu)
    verify_state(
        saved,
        {
            "mean_policy": cpu(net.state_dict()),
            "critic": cpu(critic.state_dict()),
            "log_std": cpu(log_std),
            "optimizer": cpu(adam.state_dict()),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(gpu),
        },
    )
    return {
        "device": torch.cuda.get_device_name(gpu),
        "checkpoint_sha256": digest,
        "actor_encoder_tensors": len(saved["mean_policy"]),
        "critic_tensors": len(saved["critic"]),
        "optimizer_state_entries": len(adam.state),
        "optimizer_steps_executed": 0,
        "cpu_and_cuda_rng_equal": True,
        "all_state_equal": True,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    args = cli.parse_args()
    print(json.dumps(check(args.run), indent=2))
