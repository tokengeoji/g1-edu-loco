# Author: Codex (IIC)
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from simulation.isaaclab.stair_contact_motion import LEGACY, MATERIAL, RULE_IDS
from simulation.isaaclab.stair_curriculum_health import curriculum_progress
from simulation.isaaclab.stair_material_phase import verify_state
from simulation.isaaclab.stair_slip import LoadedFootSlip, MATERIAL_GAIT_RULE_ID, slip_report_valid
from simulation.isaaclab.test_stair_curriculum_health import setup_run, write


def test_material_finish_rejects_legacy_velocity_witness():
    for estimator in (MATERIAL, LEGACY):
        monitor = LoadedFootSlip(estimator)
        assert monitor.observe(1, [100,100], [0,0], 10) is None
        report = dict(monitor.report(), gait_rule_id=MATERIAL_GAIT_RULE_ID)
        assert slip_report_valid(report, 1) is (estimator == MATERIAL)


def test_motion_rule_requires_an_explicit_new_scope_and_correct_estimator():
    for phase, estimator, expected in [('1', MATERIAL, MATERIAL_GAIT_RULE_ID),
                                       ('1', LEGACY, None), ('0', MATERIAL, 'impact-free-balanced-route-slip-v3')]:
        env = dict(os.environ, G1_STAIR_MATERIAL_PHASE=phase, G1_STAIR_SLIP_ESTIMATOR=estimator)
        p = subprocess.run([sys.executable, '-c', 'from simulation.isaaclab.stair_slip import SAFE_GAIT_RULE_ID; print(SAFE_GAIT_RULE_ID)'],
                           env=env, capture_output=True, text=True, check=False)
        if expected:
            assert p.returncode == 0 and p.stdout.strip() == expected
        else:
            assert p.returncode and 'requires material-displacement-v2' in p.stderr


def test_changed_adam_moment_cannot_be_reported_as_an_exact_fork():
    original = {k:torch.tensor([1.]) for k in ('mean_policy','critic','log_std','torch_rng','cuda_rng')}
    original['optimizer'] = {'state':{0:{'exp_avg':torch.tensor([0.1]), 'step':torch.tensor(10)}}}
    child = copy.deepcopy(original)
    verify_state(original, child)
    child['optimizer']['state'][0]['exp_avg'].add_(0.01)
    with pytest.raises(ValueError, match='continuation round-trip'):
        verify_state(original, child)


def test_health_starts_at_material_parent_and_rejects_legacy_mixed_scope(tmp_path):
    manifest, session = setup_run(tmp_path)
    phase = dict(parent_update=52, parent_sha256='1'*64, slip_rule_id=RULE_IDS[MATERIAL])
    manifest.update(material_phase=phase, material_bootstrap_sha256='2'*64, gait_rule_id=MATERIAL_GAIT_RULE_ID)
    session.update(material_phase=phase, ppo_updates=52, gait_rule_id=MATERIAL_GAIT_RULE_ID)
    write(tmp_path/'manifest.json', manifest)
    state, alert = curriculum_progress(tmp_path, session, {'last_review_update':99, 'best':[75]*3})
    assert not alert and state['expected_update'] == 52 and state['scope']['parent_sha256'] == '2'*64
    assert state['scope']['gait_rule_id'] == MATERIAL_GAIT_RULE_ID and 'best' not in state
    session['material_phase'] = dict(phase, parent_update=51)
    state, alert = curriculum_progress(tmp_path, session, {})
    assert not alert and state['status'] == 'invalid_evaluation_evidence'
