# Author: Codex (IIC)
from hashlib import sha256
import json
import os
import time
from pathlib import Path

import pytest

from simulation.isaaclab.stair_curriculum_health import curriculum_progress


def churn_link(path, alias):
    # Some filesystems give several consecutive syscalls the same ctime.
    before = path.stat().st_ctime_ns
    for _ in range(200):
        os.link(path, alias)
        alias.unlink()
        if path.stat().st_ctime_ns != before:
            return
        time.sleep(.005)
    pytest.fail("Filesystem did not advance ctime during hard-link creation/removal")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def setup_run(training):
    courses = [dict(kind=k, geometry=dict(riser_height_m=h, going_m=g), command_protocol="operator-clock-v1")
               for g in (.25, .26, .275, .29, .3) for h in (.05, .065, .1, .15, .2)
               for k in ("up", "down", "continuous")]
    manifest = dict(argv=["--eval-every", "5"], courses=courses, seed=31001, gait_rule_id="strict")
    write(training/"manifest.json", manifest)
    phase = dict(schema=1, mode="entry", parent_update=10, parent_sha256=sha256(b"10").hexdigest())
    return manifest, dict(training_command_curriculum=phase, gait_rule_id="strict", ppo_updates=11)


def make_panel(training, manifest, phase, update, *, mode=None, policy="student_mean", raw_seed=31001):
    digest = sha256(str(update).encode()).hexdigest()
    checkpoint = training/"trace-checkpoints"/f"{digest}.pt"
    checkpoint.parent.mkdir(exist_ok=True)
    checkpoint.write_bytes(str(update).encode())
    blob = b"sealed dataset"
    dataset = dict(path="episodes.npz", sha256=sha256(blob).hexdigest())
    spec = dict(mode=mode or phase["mode"], seed=31001, rollout=0)
    cells, lanes = [], []
    for slot, course in enumerate(manifest["courses"]):
        name = dict(course=course["kind"], rise_m=course["geometry"]["riser_height_m"],
                    going_m=course["geometry"]["going_m"], slot=slot, outcome="deadline")
        lanes.append(dict(**name, success=False, support=dict(descent_levels=0, ascent_levels=0),
                          accepted_ticks=10, course_geometry={**course, "command_protocol":spec["mode"], "command_experiment":spec}))
        cells.append(dict(**name, first_stair_contact_observed=0, first_stair_contact_tick=None,
                          first_stair_contact_later_treads_only=0, first_stable=False, collision_on_first_stair_contact=0))
    rec = dict(lanes=lanes, status="recorded", archive_kind="all_started_episodes", policy_mode=policy,
               checkpoint_sha256=digest, checkpoint_path=str(checkpoint), seed=raw_seed, gait_rule_id="strict", dataset=dataset)
    payload = json.dumps(rec).encode()
    rhash = sha256(payload).hexdigest()
    receipt = Path("all-rollouts")/rhash/"receipt.json"
    archived = training/"partial-traces"/receipt
    archived.parent.mkdir(parents=True)
    archived.write_bytes(payload)
    (archived.parent/dataset["path"]).write_bytes(blob)
    folder = training/"curriculum-evaluations"
    if phase.get("previous"):
        folder /= phase["mode"]
    panel = folder/f"{update:08d}-{digest}.json"
    write(panel, dict(ppo_updates=update, checkpoint_sha256=digest, command_experiment=spec, trials=75,
                      reached=0, first_collisions=0, safe_completions=0, cells=cells, terminal_causes={"deadline":75},
                      raw=dict(receipt_path=str(receipt), receipt_sha256=rhash, dataset_sha256=dataset["sha256"])))
    return panel, archived


def test_wrong_phase_cannot_set_best_or_cooldown(tmp_path):
    manifest, session = setup_run(tmp_path)
    phase = session["training_command_curriculum"]
    make_panel(tmp_path, manifest, phase, 10)
    make_panel(tmp_path, manifest, phase, 11)
    poll = lambda prior: curriculum_progress(tmp_path, session, prior, review_interval=1)
    state, alert = poll({"last_review_update":500, "best":[75,75,75]})
    assert alert and state["update"] == 11 and state["best"] == [0,0,0]
    assert poll(state) == (state,False)
    phase = dict(phase, mode="next-entry", previous=phase, parent_update=11, parent_sha256=state["sha256"])
    session["training_command_curriculum"] = phase
    waiting, alert = poll(state)
    assert waiting["status"] == "awaiting_panel" and not alert and "primary" not in waiting
    make_panel(tmp_path, manifest, phase, 11)
    fresh, alert = poll(state)
    assert not alert and fresh["last_improved_update"] == fresh["last_review_update"] == 11


@pytest.mark.parametrize("bad", ["policy", "seed", "hash", "grid", "missing", "duplicate"])
def test_wrong_evidence_never_alerts(tmp_path, bad):
    manifest, session = setup_run(tmp_path)
    phase = session["training_command_curriculum"]
    if bad != "missing":
        make_panel(tmp_path, manifest, phase, 10)
    panel, archive = make_panel(tmp_path, manifest, phase, 11, policy="ppo_sample" if bad=="policy" else "student_mean",
                                raw_seed=2 if bad=="seed" else 31001)
    if bad == "hash":
        assert curriculum_progress(tmp_path, session, {})[0]["status"] == "verified"
        (archive.parent/"episodes.npz").write_bytes(b"damaged")
    if bad == "grid":
        record = json.loads(panel.read_text())
        record["cells"][16]["slot"] = 15
        write(panel, record)
    if bad == "duplicate":
        (panel.parent/("00000011-"+"0"*64+".json")).write_bytes(panel.read_bytes())
    state, alert = curriculum_progress(tmp_path, session, {}, review_interval=1)
    assert not alert and state["status"] in ("missing_panel","invalid_evaluation_evidence")


@pytest.mark.parametrize("artifact", ["dataset", "checkpoint"])
@pytest.mark.parametrize("change", ["link_unlink", "same_size_corruption", "replace_inode"])
def test_change_between_hash_and_panel_seal(tmp_path, monkeypatch, artifact, change):
    from simulation.isaaclab import stair_curriculum_health as health

    manifest, session = setup_run(tmp_path)
    phase = session["training_command_curriculum"]
    panel, receipt = make_panel(tmp_path, manifest, phase, 10)
    target = (receipt.parent / "episodes.npz" if artifact == "dataset"
              else tmp_path / "trace-checkpoints" / (phase["parent_sha256"] + ".pt"))
    session["ppo_updates"] = 10
    original = health._verify_file
    alias = tmp_path / "backup"
    observed = []

    def change_after_hash(path, expected):
        original(path, expected)
        if path != target or observed:
            return
        before = path.stat()
        if change == "link_unlink":
            churn_link(path, alias)
        elif change == "same_size_corruption":
            payload = path.read_bytes()
            path.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            if path.stat().st_ctime_ns == before.st_ctime_ns:
                churn_link(path, alias)
        else:
            alias.write_bytes(path.read_bytes())
            alias.replace(path)
        observed.append(path)

    monkeypatch.setattr(health, "_verify_file", change_after_hash)
    state, alert = curriculum_progress(tmp_path, session, {})
    assert observed == [target] and not alert
    if change == "link_unlink":
        assert state["status"] == "verified" and state["primary"]["score_path"] == str(panel)
        assert curriculum_progress(tmp_path, session, state) == (state, False)
    else:
        assert state["status"] == "invalid_evaluation_evidence" and "primary" not in state
        if change == "same_size_corruption":
            assert curriculum_progress(tmp_path, session, state)[0]["status"] == "invalid_evaluation_evidence"


def test_continuous_link_churn_waits_for_a_verified_snapshot(tmp_path, monkeypatch):
    from simulation.isaaclab import stair_curriculum_health as health

    manifest, session = setup_run(tmp_path)
    phase = session["training_command_curriculum"]
    make_panel(tmp_path, manifest, phase, 10)
    _, receipt = make_panel(tmp_path, manifest, phase, 11)
    dataset = receipt.parent / "episodes.npz"
    prior, _ = curriculum_progress(tmp_path, dict(session, ppo_updates=10), {})
    original = health._file_sha

    def link_after_every_hash(path, stamp):
        value = original(path, stamp)
        if path == dataset:
            churn_link(path, tmp_path / "backup")
        return value

    with monkeypatch.context() as patch:
        patch.setattr(health, "_file_sha", link_after_every_hash)
        state, alert = curriculum_progress(tmp_path, session, prior)
    assert not alert and state["status"] == "awaiting_stable_evidence" and state["expected_update"] == 11
    assert state["primary"] == prior["primary"] and state["last_review_update"] == 10
    finished, _ = curriculum_progress(tmp_path, session, state)
    assert finished["status"] == "verified" and finished["update"] == 11
