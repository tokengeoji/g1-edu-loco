"""Prepare a bounded legacy-Adam continuation from the same material migration parent."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch


def read(path):
    return json.loads(path.read_text())


def prepare(run, destination):
    config = read(run / "adaptive-ppo-launch.json")
    parent = run / "optimizer-migration-v2" / f"checkpoint-{config['parent_sequence']}.pt"
    with parent.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != config["parent_sha256"]:
            raise ValueError("Control parent checksum differs")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    source = run / "training"
    manifest = read(source / "manifest.json")
    progress = checkpoint["progress"]
    if (progress["ppo_updates"] != config["parent_update"] or progress["checkpoint_sequence"] != config["parent_sequence"]
            or len(checkpoint["optimizer"]["param_groups"]) != 1 or not manifest.get("material_phase")
            or manifest["material_phase"] != progress["material_phase"]):
        raise ValueError("Expected the exact single-Adam material migration parent")
    destination.mkdir()
    output = destination / "training"
    output.mkdir()
    (output / "rolling").mkdir()
    shutil.copyfile(parent, output / "rolling" / f"checkpoint-{progress['checkpoint_sequence'] % 2}.pt")
    for name in ("manifest.json", manifest["gait_rule_id"]+".json", "training-command-curriculum.json",
                 "training-heading-reward.json", "training-approach.json", "material-provenance.json"):
        shutil.copyfile(source / name, output / name)
    shutil.copytree(source / "initialization-evidence", output / "initialization-evidence")
    (output / "verification").mkdir()
    shutil.copyfile(source / "verification/plan.json", output / "verification/plan.json")
    (output / "session.json").write_text(json.dumps(progress, indent=2)+"\n")
    provenance = dict(comparison="legacy Adam, 4 fresh native on-policy rollouts", parent=config,
                      seed=manifest["continual"]["seed"], target_update=progress["ppo_updates"]+4,
                      teacher=False, gait_rule_id=progress["gait_rule_id"], training_command="random-speed-entry-v3")
    (destination / "comparison.json").write_text(json.dumps(provenance, indent=2)+"\n")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("run", type=Path)
    args.add_argument("destination", type=Path)
    parsed = args.parse_args()
    prepare(parsed.run, parsed.destination)
