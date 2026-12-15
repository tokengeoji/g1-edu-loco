# Author: Codex (IIC)
import json

import pytest

from simulation.isaaclab.stair_checkpoint_provenance import public_command_fields
from simulation.isaaclab.stair_heading_phase import load_heading_phase
from simulation.isaaclab.stair_heading_reward import HEADING_REWARD_SPEC


def test_reward_parent_and_checkpoint_restore(tmp_path):
    sha = "a" * 64
    phase = dict(schema=1, parent_update=265, parent_sha256=sha, config=HEADING_REWARD_SPEC)
    marker = tmp_path / "training-heading-reward.json"
    progress = dict(ppo_updates=265, command_protocol="operator-clock-v1")
    def load(digest):
        return load_heading_phase(tmp_path, progress, None, lambda _: digest)
    assert load(sha) is None
    marker.write_text(json.dumps(phase))
    assert load(sha) == phase
    with pytest.raises(ValueError):
        load("b" * 64)
    progress.update(ppo_updates=266, training_heading_reward=phase)
    assert load("b" * 64) == phase
    assert public_command_fields(progress)["training_heading_reward"] == phase
    marker.write_text(json.dumps(dict(phase, parent_sha256="c"*64)))
    with pytest.raises(ValueError):
        load("b" * 64)
    marker.unlink()
    assert load("b" * 64) == phase
