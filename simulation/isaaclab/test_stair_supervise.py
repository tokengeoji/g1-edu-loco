import hashlib
import json
import subprocess

import pytest

from simulation.isaaclab.stair_resume_contract import INTEGRATED, PRE_INTEGRATION, compatible_resume_course
from simulation.isaaclab.stair_slip import LEGACY_SAFE_GAIT_RULE_ID, MATERIAL_GAIT_RULE_ID
from simulation.isaaclab.stair_supervise import launch, supervise


@pytest.mark.parametrize("material", [False, True])
def test_durable_launch_reuses_parent_and_original_safety_phase(tmp_path, material):
    code = tmp_path / "code"
    code.mkdir()
    subprocess.run(["git", "init", "-q", str(code)], check=True)
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@localhost", "commit",
                    "--allow-empty", "-qm", "fixture"], cwd=code, check=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=code, text=True).strip()
    root = tmp_path / "run"
    training = root / "training"
    training.mkdir(parents=True)
    archive = root / "optimizer-migration-v2"
    archive.mkdir()
    checkpoint = archive / "checkpoint-310.pt"
    checkpoint.write_bytes(b"pinned")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    rule = MATERIAL_GAIT_RULE_ID if material else LEGACY_SAFE_GAIT_RULE_ID
    manifest = dict(official_initialization={"mode": "author-stair-onnx-finetune-v1"},
                    gait_rule_id=rule, continual=dict(num_envs=75, seed=31001, eval_every=5))
    if material:
        manifest["material_phase"] = {"parent_update": 285}
    (training / "manifest.json").write_text(json.dumps(manifest))
    (root / "adaptive-ppo-launch.json").write_text(json.dumps(dict(run=root.name, commit=revision, worktree=str(code),
            model="/workspace/stair-model", parent_sequence=310, parent_sha256=digest, live_port=8765, gait_rule_id=rule)))
    first = launch(root)
    assert first == launch(root)
    _, args, env = first
    assert "--resume" in args and "--adaptive-official-ppo" in args
    assert args[args.index("--optimizer-parent-sha256") + 1] == digest
    assert env["G1_STAIR_MATERIAL_PHASE"] == str(int(material))
    assert env["G1_STAIR_SLIP_ESTIMATOR"] == ("material-displacement-v2" if material else "prior-twist-v1")
    checkpoint.write_bytes(b"other")
    with pytest.raises(ValueError, match="checksum"):
        launch(root)


@pytest.mark.parametrize("status", ["completed", "interrupted"])
def test_supervisor_respects_intentional_stop(tmp_path, status):
    (tmp_path / "training").mkdir()
    (tmp_path / "training/session.json").write_text(json.dumps(dict(status=status)))
    supervise(tmp_path, handoff=False)
    assert not (tmp_path / "trainer.pid").exists()


def test_reviewed_legacy_source_pair_only(monkeypatch):
    monkeypatch.setenv("G1_STAIR_TRAIN_CONTACT", "strict")
    monkeypatch.setenv("G1_STAIR_REWARD_PROFILE", "legacy")
    monkeypatch.setenv("G1_STAIR_DISCOUNT", "1")
    assert compatible_resume_course(PRE_INTEGRATION, INTEGRATED, MATERIAL_GAIT_RULE_ID)
    assert not compatible_resume_course(PRE_INTEGRATION, "unknown", MATERIAL_GAIT_RULE_ID)
    monkeypatch.setenv("G1_STAIR_TRAIN_CONTACT", "bounded-contact-v1")
    assert not compatible_resume_course(PRE_INTEGRATION, INTEGRATED, MATERIAL_GAIT_RULE_ID)


def test_optimizer_only_deployment_accepts_existing_heading_curriculum():
    from simulation.isaaclab.stair_random_command import heading_curriculum_supported

    assert heading_curriculum_supported("random-speed-entry-v3")
    assert heading_curriculum_supported("random-speed-entry-v4")
    assert not heading_curriculum_supported("unknown")


def test_fork_preserves_existing_optimizer_origin():
    from simulation.isaaclab.stair_supervise import optimizer_origin

    fork, origin = "f" * 64, "b" * 64
    phase = dict(parent_optimizer="v4", optimizer="v4", historical_optimizer_parent=origin, parent_sha256=fork)
    assert optimizer_origin(phase, fork) == origin
    assert optimizer_origin(dict(phase, parent_optimizer="v3"), fork) == fork
    assert optimizer_origin(None, fork) == fork
    with pytest.raises(ValueError, match="Invalid optimizer lineage"):
        optimizer_origin(phase, origin)
