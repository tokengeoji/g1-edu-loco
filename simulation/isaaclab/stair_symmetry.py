"""Sagittal reflection in the released Stair actor's coordinates."""
from functools import lru_cache
import json
import os

import torch

from simulation.isaaclab.stair_policy import OBS_WIDTHS, _contract_rows

MIRROR = "mirror-v1"
COEFFICIENT = .02


def mirror_settings(profile):
    if profile not in ("off", MIRROR):
        raise ValueError(f"Unknown Stair symmetry profile {profile!r}")
    return dict(profile=profile, coefficient=COEFFICIENT if profile == MIRROR else 0.,
                loss="mean squared raw-action defect divided by detached mirrored behavior variance",
                target="detached reflected current policy mean", history="reflect each of eight frames; preserve time order")


def configured_symmetry(manifest):
    profile = os.environ.get("G1_STAIR_SYMMETRY_PROFILE", "off")
    settings = mirror_settings(profile)
    if manifest is not None:
        hyper = manifest.get("hyperparameters", {})
        if hyper.get("symmetry_profile", "off") != profile or (
                "symmetry_loss" in hyper and hyper["symmetry_loss"] != settings):
            raise ValueError("Symmetry profile or loss disagrees with recorded run manifest")
    return profile


class StairMirror:
    def __init__(self, rows, device, dtype):
        ordered = sorted(rows.values(), key=lambda row: int(row["actor_index"]))
        names = [row["item"] for row in ordered]
        pairs = [s.replace("left_", "right_", 1) if s.startswith("left_")
                 else s.replace("right_", "left_", 1) if s.startswith("right_") else s for s in names]
        ix = torch.tensor([names.index(name) for name in pairs], device=device)
        if len(names) != 29 or not torch.equal(ix[ix], torch.arange(29, device=device)):
            raise ValueError("Invalid mirrored Stair joint permutation")
        # For reflection P=diag(1,-1,1), the axial vector transforms by det(P)P.
        # Derive the sign in engine coordinates from the paired revolute axes,
        # then compose source and destination actor-to-engine conventions.
        tensor = lambda value: torch.as_tensor(value, device=device, dtype=dtype)
        axis = tensor([json.loads(row["axis_local_xyz"]) for row in ordered])
        reflected = axis[ix] * tensor([-1., 1., -1.])
        engine_parity = (reflected * axis).sum(-1)
        if not torch.allclose(reflected, engine_parity[:, None] * axis) or not torch.all(engine_parity.abs() == 1):
            raise ValueError("Paired joint axes do not admit sagittal reflection")
        def column(name):
            return tensor([float(r[name]) for r in ordered])
        sign, default, scale = (column(k) for k in ("actor_to_mj_sign", "q_default_mj_rad", "action_scale_rad"))
        if not torch.all(sign.abs() == 1) or not torch.all(scale > 0):
            raise ValueError("Invalid Stair actor conversion")
        self.index = ix
        self.velocity_sign = sign * engine_parity * sign[ix]
        self.position_offset = sign * (engine_parity * default[ix] - default)
        self.action_scale = self.velocity_sign * scale[ix] / scale
        self.action_offset = self.position_offset / scale
        self.angular_sign = tensor([-1., 1., -1.])
        self.gravity_sign = tensor([1., -1., 1.])
        self.command_sign = tensor([1., -1., -1.])

    def action(self, a):
        return a[..., self.index] * self.action_scale + self.action_offset

    def observation(self, body, depth):
        if body.ndim != 2 or body.shape[1] != 768 or depth.shape != (len(body), 8, 18, 32):
            raise ValueError("Expected native Stair body and depth histories")
        terms = [part.reshape(len(body), 8, width) for part, width in
                 zip(body.split([8*w for w in OBS_WIDTHS], 1), OBS_WIDTHS, strict=True)]
        angular, gravity, command, pos, velocity, previous_raw = terms
        reflected = (angular * self.angular_sign, gravity * self.gravity_sign, command * self.command_sign,
                     pos[..., self.index] * self.velocity_sign + self.position_offset,
                     velocity[..., self.index] * self.velocity_sign, self.action(previous_raw))
        return torch.cat([term.flatten(1) for term in reflected], dim=1), depth.flip((-1,))

    def mean_loss(self, net, body, depth, reference, behavior_log_std):
        mirrored_body, mirrored_depth = self.observation(body, depth)
        residual = net(mirrored_body, mirrored_depth) - self.action(reference.detach())
        sigma = self.action_scale.abs() * behavior_log_std.detach().exp()[self.index]
        return (residual / sigma).square().mean(), residual.detach().square().mean()


@lru_cache(maxsize=8)
def stair_mirror(device, dtype):
    return StairMirror(_contract_rows(), device, dtype)
