# Author: Codex (IIC)
"""Read training-command provenance from the exact official weights submitted for backup."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re


def public_command_fields(record, *, include_base=False):
    """Legacy receipts without a curriculum retain their original command protocol."""
    base = record["command_protocol"]
    phase = record.get("training_command_curriculum")
    if phase is None:
        fields = {"training_command_protocol": base} if include_base or "training_command_protocol" in record else {}
    else:
        mode = phase["mode"]
        parent = phase["parent_update"]
        digest = phase["parent_sha256"]
        if (phase["schema"] != 1 or not isinstance(mode, str)
                or not re.fullmatch(r"random-speed(?:-entry)?-v[1-9][0-9]*", mode)
                or type(parent) is not int or not 0 <= parent <= record["ppo_updates"]
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError("Invalid command curriculum in checkpoint provenance")
        fields = dict(training_command_protocol=mode, training_command_curriculum=dict(
            schema=1, mode=mode, parent_update=parent, parent_sha256=digest))
    if "training_command_protocol" in record and record["training_command_protocol"] != fields["training_command_protocol"]:
        raise ValueError("Recorded and effective training command protocols disagree")
    if "training_heading_reward" in record:
        from simulation.isaaclab.stair_heading_phase import validate_heading_phase
        phase = record["training_heading_reward"]
        validate_heading_phase(phase, record["ppo_updates"])
        fields["training_heading_reward"] = phase
    return fields


def snapshot_metadata(path, digest, update, sequence, *, completed=False):
    import torch

    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Checkpoint bytes disagree with backup checksum")
        stream.seek(0)
        progress = torch.load(stream, map_location="cpu", weights_only=True)["progress"]
    actual = (progress["ppo_updates"], progress["checkpoint_sequence"])
    if actual != (update, sequence) and not (completed and actual[0] <= update and actual[1] <= sequence):
        raise ValueError("Pinned weights do not match rolling session counters")
    if progress.get("initialization_mode") != "author-stair-onnx-finetune-v1":
        raise ValueError("Unexpected source for official Stair checkpoint")
    result = {key: progress[key] for key in ("command_protocol", "geometry_profile", "gait_rule_id",
                                             "ppo_updates", "optimizer_steps", "transitions")}
    result.update(initialization="official-stair-onnx", **public_command_fields(progress, include_base=True))
    if completed and actual[1] != sequence:
        result["weights_checkpoint_sequence"] = actual[1]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("digest")
    cli.add_argument("update", type=int)
    cli.add_argument("sequence", type=int)
    cli.add_argument("--completed", action="store_true")
    args = cli.parse_args()
    print(json.dumps(snapshot_metadata(args.path, args.digest, args.update, args.sequence, completed=args.completed)))
