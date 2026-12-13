"""Isolated successor cadence, seal integrity and nominal restart behavior."""
import subprocess

import pytest

from simulation.isaaclab.stair_command_successor import RECORD, due_evaluations, save, sha, signature, verify


def test_phase_baseline_and_first_update_get_both_distinct_panels():
    old = {"parent_update": 285}
    phase = {"parent_update": 318}
    before = lambda i: due_evaluations(i, 5, curriculum=phase, material=old)
    after = lambda i: due_evaluations(i, 5, curriculum=phase, material=old, successor=phase)
    assert [before(i) for i in (285, 286, 318, 319, 320)] == [
        (True, True), (True, False), (False, False), (False, False), (True, True)]
    assert [after(i) for i in (318, 319, 320, 321)] == [
        (True, True), (True, True), (True, True), (False, False)]
    assert due_evaluations(1, 5, curriculum=None, material=None, force=True) == (False, True)


def test_deployment_signature_detects_service_or_manifest_changes(tmp_path):
    script = tmp_path / "service"
    script.write_text("original")
    save(tmp_path / RECORD, {"sealed_files_sha256": {"service": sha(script)}})
    key = tmp_path / "ephemeral.pem"
    subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(key)], check=True)
    signature(tmp_path, key)
    key.unlink()
    verify(tmp_path)
    script.write_text("changed")
    with pytest.raises(ValueError, match="seal mismatch"):
        verify(tmp_path)
    (tmp_path / RECORD).write_text("{}")
    with pytest.raises(subprocess.CalledProcessError):
        verify(tmp_path)
