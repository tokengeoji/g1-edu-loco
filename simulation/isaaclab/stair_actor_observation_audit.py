# Author: Codex (IIC)
"""Reconstruct the full policy call from a sealed stair action/depth archive."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_command import OPERATOR_CLOCK_PROTOCOL, operator_clock_command
from simulation.isaaclab.stair_episode_archive import restore_depth_history


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rebuild(observed, actions, scales):
    past = np.maximum(np.arange(len(actions))[:, None] + np.arange(-7,1)[None, :], 0)
    prev = np.concatenate((np.zeros_like(actions[:1]), actions[:-1]))
    pieces = [term[past].reshape(len(term),-1) * scale for term, scale in zip((*observed, prev), scales, strict=True)]
    return np.concatenate(pieces,axis=1)


def run(receipt_path, checkpoint, model_dir):
    import torch
    from simulation.isaaclab.stair_policy import load_config, OBS_TERMS, OBS_WIDTHS
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    doc = json.loads(receipt_path.read_text())
    archive = receipt_path.with_name(doc["dataset"]["path"])
    identity = digest(checkpoint)
    if doc["status"] != "recorded" or doc["policy_mode"] == "scripted_diagnostic":
        raise ValueError("Expected an intact native actor rollout")
    if digest(archive) != doc["dataset"]["sha256"] or identity != doc["checkpoint_sha256"]:
        raise ValueError("Wrong raw dataset or behavior checkpoint")
    torch.set_num_threads(1)
    released = load_config(model_dir)["observations"]["policy"]
    scales = tuple(released[name]["scale"] or 1 for name in OBS_TERMS)
    model = StairMeanPolicy().cpu().eval().requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu")["mean_policy"],strict=True)
    current = ("observed_angular","observed_gravity","command","observed_q_rel","observed_dq")
    action_names = (*current,"raw_action","body_history","behavior_mean","episode_tick",
                    "depth_history_frame_ids","depth_history_frame_ticks","depth_history_sha256")
    depth_names = ("depth_frame_id","depth_exposure_tick","depth_processed")
    with np.load(archive,allow_pickle=False) as raw:
        action_slot,depth_slot=raw["action_slot"],raw["depth_slot"]
        all_actions={name:raw["action_"+name] for name in action_names}
        all_depths={name:raw["depth_"+name.removeprefix("depth_")] for name in depth_names}
    rows=0
    clock_phase_counts=np.zeros(5,dtype=np.int64)
    max_actor=0.
    squared_error=0.
    max_body=0.
    for lane in doc["lanes"]:
        if lane["course_geometry"]["command_protocol"] != OPERATOR_CLOCK_PROTOCOL:
            raise ValueError("Native command protocol missing from sealed geometry")
        data={k:v[action_slot==lane["slot"]] for k,v in all_actions.items()}
        depth={k:v[depth_slot==lane["slot"]] for k,v in all_depths.items()}
        n=len(data["episode_tick"])
        if not np.array_equal(data["episode_tick"],np.arange(n)*10):
            raise ValueError("Broken policy clock")
        ticks=data["episode_tick"]
        phase=np.searchsorted([500,2950,3950,6150],ticks,side="right")
        clock_phase_counts+=np.bincount(phase,minlength=5)
        cmd=np.asarray([operator_clock_command(t) for t in ticks])
        if not np.array_equal(data["command"],cmd):
            raise ValueError("Actual actor command disagrees with the common external clock")
        body = rebuild([data[k] for k in current],data["raw_action"],scales)
        max_body=max(max_body,float(np.abs(body-data["body_history"]).max()))
        if not np.array_equal(body,data["body_history"]):
            raise ValueError("Packed actor contains an unexplained input or history")
        images=restore_depth_history(data,depth)
        if body.shape != (n,768) or images.shape != (n,8,18,32):
            raise ValueError("Actor ABI shape mismatch")
        with torch.inference_mode():
            for begin in range(0,n,32):
                end=min(n,begin+32)
                replay=model(torch.from_numpy(body[begin:end]),torch.from_numpy(images[begin:end])).numpy()
                delta=replay.astype(np.float64)-data["behavior_mean"][begin:end]
                max_actor=max(max_actor,float(np.abs(delta).max()))
                squared_error+=float(np.square(delta).sum())
        rows+=n
    if max_actor > .0001:
        raise ValueError(f"CPU replay disagrees with native CUDA actor by {max_actor}")
    return dict(checkpoint_sha256=identity,dataset_sha256=doc["dataset"]["sha256"],receipt=str(receipt_path),
        policy_mode=doc["policy_mode"],action_rows=rows,lanes=len(doc["lanes"]),command_protocol=OPERATOR_CLOCK_PROTOCOL,
        operator_clock_active_rows_per_phase=clock_phase_counts.tolist(),
        body_channels_per_tick=list(zip(OBS_TERMS,OBS_WIDTHS)),body_history_shape=[8,96],
        body_packing="term-major",depth_shape=[8,18,32],body_max_abs=max_body,
        mean_action_replay_max_abs=max_actor,mean_action_replay_rmse=(squared_error/(29*rows))**.5,
        critic={"dim":776,"shared_with_actor":"768 proprioceptive history channels",
                "privileged":["remaining time","three course flags","rise/0.15","normalized torso x, y, z"],
                "input_to_actor":False},
        training_only="The generic trainer supports privileged approach-teacher masking. It does not enter this actor. Official fine-tuning requires teacher-free PPO.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--model-dir",default=Path("/workspace/stair-model"),type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    result=run(args.receipt,args.checkpoint,args.model_dir)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
