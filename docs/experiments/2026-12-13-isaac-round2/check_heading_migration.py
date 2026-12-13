"""Check value and Adam migration on the real warmed parent and one archived action per lane."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path

import numpy as np
import torch

from simulation.isaaclab.stair_critic_context import HEADING, append_context, make_stair_critic
from simulation.isaaclab.stair_ppo_optimizer import restore_ppo_optimizer
from simulation.policy.training_prep.stair_network import StairMeanPolicy


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(checkpoint, receipt):
    torch.set_num_threads(2)
    meta = json.loads(receipt.read_text())
    raw = receipt.parent / meta["dataset"]["path"]
    assert digest(checkpoint) == meta["checkpoint_sha256"]
    assert digest(raw) == meta["dataset"]["sha256"]
    parent = torch.load(checkpoint, map_location="cpu", weights_only=True)
    with np.load(raw, allow_pickle=False) as archive:
        slots, starts, physics, ticks = (archive[n] for n in (
            "action_slot", "action_episode_tick", "physics_slot", "physics_accepted_tick"))
        ai = [np.flatnonzero((slots == i) & (starts <= 500))[-1] for i in range(75)]
        used_ticks = starts[ai]
        body = torch.from_numpy(archive["action_body_history"][ai])
        physics_pose = archive["physics_torso_pose"]
        torso = torch.as_tensor(np.array([
            physics_pose[np.flatnonzero((physics == i) & (ticks == tick))[0]] if tick else lane["initial_state"]["torso_pose"]
            for i, (tick, lane) in enumerate(zip(used_ticks, meta["lanes"], strict=True))]), dtype=body.dtype)
    context = []
    for lane, pose, tick in zip(meta["lanes"],torso,used_ticks,strict=True):
        geo = lane["course_geometry"]
        truth = geo["geometry"]
        context.append([1.-int(tick)*.002/geo["horizon_s"], *(float(lane["course"] == k) for k in ("up","down","continuous")),
                        lane["rise_m"]/.15, float(pose[0])/truth["finish_x_m"],
                        (float(pose[1])-lane["lane_world_y_m"])/(truth["width_m"]/2),
                        float(pose[2])-geo["spawn_floor_z_m"]])
    x = torch.cat((body, body.new_tensor(context)),dim=1)
    os.environ["G1_STAIR_CRITIC_CONTEXT"] = "legacy"
    old = make_stair_critic("cpu")
    old.load_state_dict(parent["critic"])
    os.environ["G1_STAIR_CRITIC_CONTEXT"] = HEADING
    new = make_stair_critic("cpu")
    new.load_state_dict(parent["critic"])
    net = StairMeanPolicy()
    net.load_state_dict(parent["mean_policy"])
    scale = torch.nn.Parameter(parent["log_std"].clone())
    optim = torch.optim.Adam([*net.parameters(), *new.parameters(), scale])
    restore_ppo_optimizer(optim, parent["optimizer"], net, new, scale)
    ids = parent["optimizer"]["param_groups"][1]["params"]
    old_first = parent["optimizer"]["state"][ids[0]]
    new_first = optim.state[new[0].weight]
    for field in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(old_first[field], new_first[field][:,:776])
        assert not torch.count_nonzero(new_first[field][:,776:])
    assert torch.equal(old_first["step"],new_first["step"])
    assert torch.equal(new[0].weight[:,:776],old[0].weight) and not torch.count_nonzero(new[0].weight[:,776:])
    for name,t in net.state_dict().items():
        assert torch.equal(t,parent["mean_policy"][name])
    assert torch.equal(scale,parent["log_std"])
    inputs = append_context(x, new, torso, None, None, None, None)
    difference = float((old(x)-new(inputs)).abs().max().detach())
    assert difference < 1.e-5
    return dict(parent=str(checkpoint), parent_sha256=digest(checkpoint), parent_update=parent["progress"]["ppo_updates"],
                receipt=str(receipt), receipt_sha256=digest(receipt), dataset_sha256=meta["dataset"]["sha256"],
                native_archived_lanes=75, action_start_tick_range=[int(used_ticks.min()),int(used_ticks.max())], feature_width_before=x.shape[1],
                feature_width_after=inputs.shape[1], max_value_abs_error=difference,
                gate_free_actor_inputs=["body","depth"], unchanged_actor_encoder_tensors=len(net.state_dict()),
                unchanged_log_std_dims=int(scale.numel()), original_critic_columns_bitwise_equal=True,
                original_critic_first_adam_columns_bitwise_equal=True, appended_weight_and_moments_nonzero=0,
                critic_first_adam_step=int(new_first["step"]))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("receipt",type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.checkpoint,args.receipt),indent=2))
