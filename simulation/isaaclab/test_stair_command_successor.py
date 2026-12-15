"""Isolated successor cadence, seal integrity and nominal restart behavior."""
import subprocess

import pytest

from simulation.isaaclab.stair_command_successor import (
    RECORD, active_diagnostic_phase, due_evaluations, fixed_phase_cadence, save, sha, signature, verify,
)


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


def test_awaiting_fork_baseline_uses_exact_signed_activation(tmp_path):
    prior = {"mode": "random-speed-entry-v3"}
    fork = dict(previous_mode=prior["mode"], training_mode="random-speed-entry-v5",
                parent_update=318, parent_sequence=318, parent_sha256="c" * 64)
    manifest = {"command_successor": fork}
    session = dict(status="resuming", ppo_updates=318, checkpoint_sequence=318)
    activation = dict(schema=1, previous=prior, mode=fork["training_mode"], parent_update=318, parent_sha256="c" * 64)
    save(tmp_path / "training-command-curriculum.json", activation)
    assert active_diagnostic_phase(tmp_path, manifest, session, prior) == activation
    assert active_diagnostic_phase(tmp_path, manifest, dict(session, status="collecting"), prior) == prior
    with pytest.raises(ValueError, match="Inconsistent"):
        active_diagnostic_phase(tmp_path, manifest, dict(session, checkpoint_sequence=319), prior)


def test_supplemental_fixed_cadence_includes_only_actual_fork_and_first_child():
    original = ('def accepts(manifest, update, step):\n'
                '    first = manifest["material_phase"]["parent_update"]\n'
                '    return not (update != first and (update < first or update%step))\n')
    functions = {}
    exec(fixed_phase_cadence(original), functions)
    m = {"material_phase": {"parent_update": 285}, "command_successor": {"parent_update": 318}}
    assert [update for update in range(285, 326) if functions["accepts"](m, update, 5)] == [318, 319, 320, 325]


def test_round2_equal_budget_nominal_and_v5_panels_with_an_inherited_gate(tmp_path):
    from simulation.isaaclab.stair_round2_launch import ANKLE, ROUND2, training_environment, training_factors

    normal = training_environment(ROUND2)
    ankle = training_environment(ANKLE)
    assert {k: v for k, v in ankle.items() if normal.get(k) != v} == {
        "G1_STAIR_REWARD_PROFILE": "all-support-ankle-v1"}
    assert training_factors(ankle) == dict(training_factors(normal), reward_profile="all-support-ankle-v1")
    v5 = dict(schema=1, previous={"mode":"random-speed-entry-v3"}, mode="random-speed-entry-v5",
              parent_update=318, parent_sha256="1" * 64)
    fork = dict(parent_update=320, parent_sha256="2" * 64, additional_evaluations=[323], inherited_curriculum=v5)
    save(tmp_path / "training-command-curriculum.json", v5)
    assert active_diagnostic_phase(tmp_path, {"command_successor":fork}, {"status":"resuming"}, v5) == v5
    assert [i for i in range(320, 326) if due_evaluations(i,5,curriculum=v5,material=None,successor=fork) == (True,True)] == [320,321,323,325]
