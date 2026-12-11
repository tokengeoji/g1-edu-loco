# Author: Codex (IIC)
"""Stair mean-policy architecture and verified public weight import."""
from pathlib import Path

import onnx
from onnx import numpy_helper
import torch
from torch import nn

from simulation.policy.prepare import FILES, verify


def load_layers(path, name, destination):
    filename = "exported/" + name
    graph = onnx.load_model_from_string(verify((Path(path) / filename).read_bytes(), FILES[filename])).graph
    weights = {w.name: torch.from_numpy(numpy_helper.to_array(w).copy()) for w in graph.initializer}
    for prefix, layer in destination:
        layer.load_state_dict({key: weights.pop(f"{prefix}.{key}") for key in ("weight", "bias")})
    if weights:
        raise ValueError(f"Unused initializer(s) in {filename}: {list(weights)}")


class StairMeanPolicy(nn.Module):
    """Term-major [B,768] body plus [B,8,18,32] depth; forward returns [B,29] raw means."""

    def __init__(self, model_dir=None):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(8, 4, 3, padding=1), nn.ReLU(), nn.Flatten(),
            nn.Linear(2304, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.actor = nn.Sequential(
            nn.Linear(896, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 29),
        )
        if model_dir is None:
            nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
            nn.init.zeros_(self.actor[-1].bias)
        else:
            load_layers(model_dir, "0-depth_encoder.onnx",
                        zip(("conv.conv.0", "head.model.0", "head.model.2", "head.model.4"),
                            (self.encoder[i] for i in (0, 3, 5, 7))))
            load_layers(model_dir, "actor.onnx", [(str(i), self.actor[i]) for i in (0, 2, 4, 6)])

    def forward(self, body_history, depth_history):
        features = self.encoder(depth_history)
        return self.actor(torch.cat((body_history, features), dim=1))
