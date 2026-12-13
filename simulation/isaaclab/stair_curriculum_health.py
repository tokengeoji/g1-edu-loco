# Author: Codex (IIC)
"""Read sealed training-curriculum evaluations for the CPU health watcher."""
from collections import Counter
from functools import cache
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value):
    _require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "Invalid SHA-256")
    return value


@cache
def _file_sha(path, identity):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _identity(path):
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _verify_file(path, digest):
    _require(_file_sha(path, _identity(path)) == digest, f"Hash mismatch for {path}")


def _read_json(path):
    stamp = _identity(path)
    payload = path.read_bytes()
    return json.loads(payload), (path, stamp, sha256(payload).hexdigest())


class _MetadataChurn(Exception):
    """The bytes matched, but the file metadata kept changing during the recheck."""


def _check_snapshot(path, stamp, digest):
    current = _identity(path)
    if current == stamp:
        return
    # Creating/removing a backup hard link changes ctime even for immutable bytes.
    # Keep ctime in the cache key: a same-size edit can also restore the old mtime.
    message = f"Evidence changed during verification: {path}"
    for _ in range(2):
        _require(current[:-1] == stamp[:-1], message)
        _require(_file_sha(path, current) == digest, f"Hash mismatch for {path}")
        after = _identity(path)
        if after == current:
            return
        current = after
    _require(current[:-1] == stamp[:-1], message)
    raise _MetadataChurn(f"Metadata still changing for {path}")


_verified = {}


def _panel(training, path, manifest, manifest_snapshot, scope, update):
    saved = _verified.get(path)
    if saved and scope == saved[0] and all(_identity(file) == stamp for file, stamp, _ in saved[1]):
        return saved[2]
    panel, panel_snapshot = _read_json(path)
    digest = _sha(panel["checkpoint_sha256"])
    _require(path.name == f"{update:08d}-{digest}.json" and panel["ppo_updates"] == update
             and (update != scope["parent_update"] or digest == scope["parent_sha256"]), "Panel/checkpoint mismatch")
    spec = {"mode": scope["mode"], "rollout": 0, "seed": scope["seed"]}
    raw = panel["raw"]
    rdigest = _sha(raw["receipt_sha256"])
    data_digest = _sha(raw["dataset_sha256"])
    native = training / "partial-traces"
    prepared = training / "prepared-curriculum-panels" / scope["mode"] / digest / "partial-traces"
    receipt = (native / raw["receipt_path"]).resolve()
    tail = Path("all-rollouts") / rdigest / "receipt.json"
    _require(receipt in ((native/tail).resolve(), (prepared/tail).resolve()), "Unrelated native receipt")
    record, receipt_snapshot = _read_json(receipt)
    _require(receipt_snapshot[2] == rdigest, "Receipt hash mismatch")
    _require(panel["command_experiment"] == spec and record["policy_mode"] == "student_mean"
             and record["status"] == "recorded" and record["archive_kind"] == "all_started_episodes"
             and record["checkpoint_sha256"] == digest and record["seed"] == spec["seed"]
             and record["gait_rule_id"] == scope["gait_rule_id"], "Not the fixed model, phase, seed or safety rule")
    data = record["dataset"]
    _require(data["path"] == "episodes.npz" and data["sha256"] == data_digest, "Dataset provenance mismatch")
    dataset = receipt.parent / data["path"]
    checkpoint = Path(record["checkpoint_path"])
    _require(checkpoint in (native.parent / "trace-checkpoints" / (digest+".pt"),
                            prepared.parent / "trace-checkpoints" / (digest+".pt")), "Unrelated checkpoint path")
    observed = (panel_snapshot, manifest_snapshot, receipt_snapshot,
                (dataset, _identity(dataset), data_digest), (checkpoint, _identity(checkpoint), digest))
    _verify_file(dataset, data_digest)
    _verify_file(checkpoint, digest)
    cells, lanes, courses = panel["cells"], record["lanes"], manifest["courses"]
    _require(len(cells) == len(lanes) == len(courses) == panel["trials"] == 75, "Incomplete trial grid")
    outcomes = Counter()
    seen = set()
    reached = collisions = first_stable = 0
    for slot, (cell, lane, course) in enumerate(zip(cells, lanes, courses)):
        geometry = lane["course_geometry"]
        expected = (course["kind"], course["geometry"]["riser_height_m"], course["geometry"]["going_m"])
        keys = ("course", "rise_m", "going_m")
        if spec["mode"] in ("random-speed-entry-v4", "random-speed-entry-v5"):
            from simulation.isaaclab.stair_random_command import WAYPOINT_HORIZONS_S
            course = dict(course, horizon_s=WAYPOINT_HORIZONS_S[course["kind"]])
        _require(tuple(cell[k] for k in keys) == tuple(lane[k] for k in keys) == expected
                 and lane["slot"] == cell["slot"] == slot and lane["outcome"] == cell["outcome"]
                 and geometry["command_experiment"] == spec and geometry["command_protocol"] == spec["mode"]
                 and all(geometry[k] == v for k, v in course.items() if k != "command_protocol"),
                 "Lane geometry, control or outcome mismatch")
        seen.add(expected)
        hit, contact = cell["collision_on_first_stair_contact"], cell["first_stair_contact_observed"]
        tick = cell["first_stair_contact_tick"]
        _require(hit in (0, 1) and contact in (0, 1) and hit <= contact
                 and bool(contact) == (tick is not None) and (not contact or 1 <= tick <= lane["accepted_ticks"]),
                 "Inconsistent first-contact tick")
        support = lane["support"]
        if manifest.get("material_phase"):
            rule = manifest["material_phase"]["slip_rule_id"]
            _require(support["slip_rule_id"] == rule == geometry["loaded_slip_criteria"]["rule_id"]
                     and support["slip_checked_ticks"] == lane["accepted_ticks"], "Material slip coverage mismatch")
            if lane["success"]:
                from simulation.isaaclab.stair_slip import slip_report_valid
                _require(slip_report_valid(support, lane["accepted_ticks"]), "Invalid material slip finish")
        if hit:
            guard = support["forbidden_contact"]
            _require(lane["outcome"] in ("body_collision", "foot_side_collision") and guard
                     and guard["accepted_tick"] == tick == lane["accepted_ticks"]
                     and guard["surface"] in cell["first_stair_surfaces"], "Unwitnessed first collision")
        levels = support["descent_levels" if lane["course"] == "down" else "ascent_levels"]
        stable = bool(levels >= 1 and not cell["first_stair_contact_later_treads_only"])
        _require(cell["first_stable"] is stable and lane["success"] == (lane["outcome"] == "complete"),
                 "Inconsistent support or completion")
        first_stable += stable
        reached += contact
        collisions += hit
        outcomes[lane["outcome"]] += 1
    _require(len(seen) == 75 and outcomes == panel["terminal_causes"]
             and (reached, collisions, outcomes["complete"]) ==
             (panel["reached"], panel["first_collisions"], panel["safe_completions"]), "Panel aggregate mismatch")
    result = dict(ppo_update=update, checkpoint_sha256=digest, receipt_sha256=rdigest, dataset_sha256=data_digest,
                score_path=str(path), trials=len(lanes), safe_complete=outcomes["complete"],
                safe_complete_rate=outcomes["complete"]/len(lanes), first_stair_contact_observed=reached,
                collision_on_first_stair_contact=collisions, first_contact_collision_rate=collisions/reached if reached else None,
                collision_free_first_contacts=reached-collisions, first_stable=first_stable, terminal_causes=dict(outcomes))
    for file, stamp, expected_digest in observed:
        _check_snapshot(file, stamp, expected_digest)
    # Cache the original stamps so a subsequent metadata change triggers verification again.
    _verified[path] = (scope, observed, result)
    return result


def curriculum_progress(training, session, prior, review_interval=25):
    """Replay only the active phase. A pending/missing panel cannot trigger a performance alert."""
    phase = session["training_command_curriculum"]
    scope = None
    try:
        manifest, manifest_snapshot = _read_json(training / "manifest.json")
        mode, parent, digest = phase["mode"], phase["parent_update"], _sha(phase["parent_sha256"])
        _require(phase.get("schema") == 1 and isinstance(mode, str) and re.fullmatch(r"[a-z][a-z0-9-]*", mode)
                 and type(parent) is int and 0 <= parent <= session["ppo_updates"], "Invalid active curriculum")
        material_phase = manifest.get("material_phase")
        if material_phase:
            _require(material_phase == session.get("material_phase"), "Mismatched checkpoint safety phase")
            parent, digest = material_phase["parent_update"], _sha(manifest["material_bootstrap_sha256"])
        scope = dict(mode=mode, parent_update=parent, parent_sha256=digest, seed=manifest["seed"],
                     gait_rule_id=manifest["gait_rule_id"])
        argv = manifest["argv"]
        cadence = int(argv[argv.index("--eval-every")+1])
        _require(cadence > 0 and session["gait_rule_id"] == scope["gait_rule_id"], "Invalid cadence or gait rule")
        progress = {"scope": scope, "score_kind": "safe-finishes-clear-contacts-first-support-v1"}
        previous = prior if prior.get("scope") == scope else {}
        last_review = previous.get("last_review_update", parent)
        directory = training / "curriculum-evaluations"
        if phase.get("previous"):
            directory = directory / mode
        best = None
        last_gain = parent
        latest = session["ppo_updates"]
        expected = sorted({parent, parent+1, *range(((parent+cadence-1)//cadence)*cadence, latest+1, cadence)})
        for update in expected:
            if update > latest:
                break
            matches = list(directory.glob(f"{update:08d}-*.json"))
            if not matches:
                progress.update(status="awaiting_panel" if update == latest else "missing_panel",
                                expected_update=update, last_review_update=last_review)
                return progress, False
            _require(len(matches) == 1, "Multiple checkpoints for one phase/update")
            measure = _panel(training, matches[0], manifest, manifest_snapshot, scope, update)
            score = [measure[key] for key in ("safe_complete", "collision_free_first_contacts", "first_stable")]
            if best is None or score > best:
                best, last_gain = score, update
            progress.update(update=update, sha256=measure["checkpoint_sha256"], primary=measure, score=score,
                            best=best, last_improved_update=last_gain)
        alert = progress["update"] - max(last_gain, last_review) >= review_interval
        progress.update(status="verified", last_review_update=progress["update"] if alert else last_review)
        return progress, alert
    except _MetadataChurn as error:
        retained = dict(prior) if prior.get("scope") == scope else {}
        return dict(retained, scope=scope, status="awaiting_stable_evidence",
                    expected_update=update, error=str(error)), False
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        retained = dict(prior) if scope and prior.get("scope") == scope else {}
        return dict(retained, scope=scope, status="invalid_evaluation_evidence", error=str(error)), False
