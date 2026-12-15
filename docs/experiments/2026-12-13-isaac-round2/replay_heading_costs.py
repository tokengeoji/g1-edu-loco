"""Replay old and new reward functions at every accepted substep of a sealed fixed-policy panel."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_heading_phase import HEADING_V2
from simulation.isaaclab.stair_heading_reward import HEADING_TERMS, StairHeadingReward


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def replay(receipt):
    meta = json.loads(receipt.read_bytes())
    raw = receipt.parent / meta["dataset"]["path"]
    assert digest(raw) == meta["dataset"]["sha256"]
    lanes = meta["lanes"]
    initial = np.array([l["initial_state"]["torso_pose"] for l in lanes])
    centers = [l["lane_world_y_m"] for l in lanes]
    old, new = [StairHeadingReward(initial, centers, mode) for mode in (True, HEADING_V2)]
    with np.load(raw, allow_pickle=False) as arc:
        slot, tick, pose = (arc[k] for k in ("physics_slot", "physics_accepted_tick", "physics_torso_pose"))
        ai, starts, ends, requested, issued = (arc["action_"+k] for k in
                                               ("slot","episode_tick","accepted_tick","requested_command","command"))
    physics = np.full((int(tick.max())+1, len(lanes), 7), np.nan)
    physics[tick, slot] = pose
    sums = np.zeros((2,len(lanes),len(HEADING_TERMS)))
    duration = dict(stand=0, straight=0, steering_reverse=0)
    for start in np.unique(starts):
        take = starts == start
        lanes_at = ai[take]
        counts = np.zeros(len(lanes), dtype=int)
        counts[lanes_at] = ends[take]-start
        assert np.all(counts >= 0) and np.all(counts<=10)
        commands = [np.zeros((len(lanes),3)) for _ in range(2)]
        commands[0][lanes_at], commands[1][lanes_at] = requested[take], issued[take]
        positions = physics[start+1:start+1+int(counts.max())]
        for i, reward in enumerate((old,new)):
            sums[i] += reward.action_penalties(positions, counts, commands[i])
        straight = (commands[1][:,0]>0) & (commands[1][:,1:]==0).all(axis=1)
        stand = (commands[1]==0).all(axis=1)
        for label,mask in (("straight",straight),("stand",stand),("steering_reverse",~(straight|stand))):
            duration[label] += int(counts[mask].sum())
    assert sum(duration.values()) == len(tick) == sum(l["accepted_ticks"] for l in lanes)
    return dict(checkpoint_sha256=meta["checkpoint_sha256"], receipt_sha256=digest(receipt), raw_sha256=digest(raw),
                evaluated_lanes=len(lanes), accepted_ticks=len(tick), issued_command_ticks=duration,
                signed_costs_summed_across_lanes={mode:dict(zip(HEADING_TERMS, rows.sum(axis=0).tolist(),strict=True))
                    for mode,rows in zip(("v1","v2"),sums,strict=True)},
                lanes_with_changed_cost=int((np.abs(sums[1]-sums[0]).max(axis=1)>1e-9).sum()),
                original_safe_completions=sum(l["outcome"]=="complete" for l in lanes),
                interpretation="Offline reward replay on identical recorded actions; it does not measure a trained policy change.")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    print(json.dumps(replay(p.parse_args().receipt),indent=2))
