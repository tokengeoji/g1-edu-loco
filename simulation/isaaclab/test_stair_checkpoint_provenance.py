# Author: Codex (IIC)
from hashlib import sha256

import pytest
import torch

from simulation.isaaclab.stair_checkpoint_provenance import public_command_fields, snapshot_metadata


BASE = "operator-clock-v1"
PHASE = dict(schema=1, mode="random-speed-entry-v3", parent_update=232, parent_sha256="e"*64)


def test_project_handover_without_private_receipt_fields():
    private = dict(PHASE, previous={"private": "history"}, path="/local")
    old = dict(ppo_updates=233, command_protocol=BASE, private_url="hidden")
    assert public_command_fields(old) == {}
    assert public_command_fields(dict(old, training_command_curriculum=private)) == {
        "training_command_protocol": PHASE["mode"], "training_command_curriculum": PHASE}
    with pytest.raises(ValueError):
        public_command_fields(dict(old, training_command_curriculum=dict(PHASE, parent_update=234)))
    with pytest.raises(ValueError):
        public_command_fields(dict(old, training_command_protocol="different"))


def test_fingerprint_and_publication_counters_bind_the_weights(tmp_path):
    p = tmp_path/"snapshot.pt"
    progress = dict(ppo_updates=233, checkpoint_sequence=235, optimizer_steps=20, transitions=50,
                    command_protocol=BASE, geometry_profile="geometry", gait_rule_id="gait",
                    initialization_mode="author-stair-onnx-finetune-v1")
    torch.save(dict(progress=progress), p)
    digest = sha256(p.read_bytes()).hexdigest()
    assert snapshot_metadata(p, digest, 233, 235)["training_command_protocol"] == BASE
    with pytest.raises(ValueError):
        snapshot_metadata(p, digest, 234, 236)
    with pytest.raises(ValueError):
        snapshot_metadata(p, "a"*64, 233, 235)
    torch.save(dict(progress=dict(progress, training_command_curriculum=PHASE)), p)
    restored = snapshot_metadata(p, sha256(p.read_bytes()).hexdigest(), 240, 246, completed=True)
    assert restored["weights_checkpoint_sequence"] == 235
    assert restored["ppo_updates"] == 233 and restored["training_command_curriculum"] == PHASE
