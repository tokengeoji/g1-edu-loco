# Author: Codex (IIC)
"""Privileged value features for isolated Stair PPO comparisons."""
import os

import numpy as np
import torch
from torch import nn

from simulation.isaaclab.stair_slip import MAX_BURST_M, MAX_WINDOW_EXCESS_M

LEGACY_WIDTH = 776
MODE = "contact-terrain-v1"
HEADING = "heading-v1"
HEADING_FIELDS = ("sin_torso_yaw", "cos_torso_yaw_minus_one")
HEADING_WIDTH = LEGACY_WIDTH + len(HEADING_FIELDS)
FIELDS = ("body_vx", "body_vy", "body_vz", "going_m", "left_edge_dx", "left_edge_dz",
          "right_edge_dx", "right_edge_dz", "left_load_bw", "right_load_bw",
          "left_slip_m_s", "right_slip_m_s", "left_burst_ratio", "right_burst_ratio",
          "left_window_ratio", "right_window_ratio")
EXTENDED_WIDTH = LEGACY_WIDTH + len(FIELDS)


class StairCritic(nn.Sequential):
    """Keep first-layer Parameter identity across compatible checkpoint restoration."""
    def with_context(self, width=EXTENDED_WIDTH):
        layer = self[0]
        if width not in (HEADING_WIDTH, EXTENDED_WIDTH) or layer.in_features not in (LEGACY_WIDTH, width):
            raise ValueError("Incompatible privileged critic feature schema")
        if layer.in_features != width:
            with torch.no_grad():
                layer.weight.data = torch.nn.functional.pad(layer.weight.data, (0, width - LEGACY_WIDTH))
            layer.in_features = width

    def load_state_dict(self, state_dict, strict=True, assign=False):
        width = state_dict["0.weight"].shape[1]
        if width in (HEADING_WIDTH, EXTENDED_WIDTH):
            self.with_context(width)
        elif width == LEGACY_WIDTH and self[0].in_features != LEGACY_WIDTH:
            state_dict = dict(state_dict)
            state_dict["0.weight"] = torch.nn.functional.pad(state_dict["0.weight"], (0, self[0].in_features - width))
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


def make_stair_critic(device):
    mode = os.environ.get("G1_STAIR_CRITIC_CONTEXT", "legacy")
    if mode not in ("legacy", MODE, HEADING):
        raise ValueError(f"Unknown critic context {mode!r}")
    critic = StairCritic(nn.Linear(LEGACY_WIDTH, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1)).to(device)
    if mode != "legacy":
        critic.with_context(HEADING_WIDTH if mode == HEADING else EXTENDED_WIDTH)
    return critic


def align_critic_adam(optimizer, critic):
    weight = critic[0].weight
    for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        state = optimizer.state.get(weight, {})
        moment = state.get(name)
        if moment is not None and moment.shape != weight.shape:
            if moment.shape != (256, LEGACY_WIDTH) or weight.shape not in ((256, EXTENDED_WIDTH), (256, HEADING_WIDTH)):
                raise ValueError("Incompatible critic Adam moment")
            state[name] = torch.nn.functional.pad(moment, (0, weight.shape[1] - LEGACY_WIDTH))


def append_context(base, critic, torso, velocity, feet, courses, trackers):
    if critic[0].in_features == LEGACY_WIDTH:
        return base
    if critic[0].in_features == HEADING_WIDTH:
        w, x, y, z = torso[:, 3:7].unbind(dim=1)
        yaw = torch.atan2(2 * (w*z + x*y), w*w + x*x - y*y - z*z)
        return torch.cat((base, yaw.sin()[:, None], (yaw.cos() - 1.)[:, None]), dim=1)
    # Rotate world-frame linear velocity into the torso frame (wxyz orientation).
    q = torso[:, 3:7]
    cross = 2 * torch.linalg.cross(q[:, 1:], velocity[:, :3])
    local_vel = velocity[:, :3] - q[:, :1] * cross + torch.linalg.cross(q[:, 1:], cross)
    foot_xyz = feet[:, :, :3].detach().cpu().numpy()
    table = []
    for course, tracker, foot in zip(courses, trackers, foot_xyz, strict=True):
        edges, tops = course._edges, course._heights
        # The right edge of each box is the leading edge of the next surface.
        current = np.searchsorted(edges, foot[:, 0], side="right").clip(max=len(edges) - 1)
        next_top = tops[np.minimum(current + 1, len(tops) - 1)]
        dx_dz = np.column_stack((edges[current] - foot[:, 0], next_top - foot[:, 2]))
        slip = tracker.slip
        bursts = np.asarray(slip.distance) / MAX_BURST_M if slip else (0., 0.)
        windows = np.asarray(slip.excess) / MAX_WINDOW_EXCESS_M if slip else (0., 0.)
        table.append([course.going_m, *dx_dz.flatten(), *(tracker.value_load / tracker.weight),
                      *tracker.value_slip_speed, *bursts, *windows])
    result = torch.cat((base, local_vel, base.new_tensor(table)), dim=1)
    if result.shape[1] != EXTENDED_WIDTH:
        raise ValueError("Privileged state dimensions disagree")
    return result
