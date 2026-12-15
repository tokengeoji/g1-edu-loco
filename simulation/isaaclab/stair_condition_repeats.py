# Author: Codex (IIC)
"""Follow sealed student victories and repeat each distinct behavior on one fixed stair condition."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from pickle import UnpicklingError
from random import Random
import sqlite3
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import sleep, time

from simulation.isaaclab.stair_course import GAIT_RULE_ID, HEIGHTS_M, HOLD_STEPS, KINDS, PHYSICS_DT, TRAIN_GOINGS_M
from simulation.isaaclab.stair_robustness import (
    PILOT_GEOMETRY, attempt_directory, block_result, digest, outcomes, read,
)
from simulation.isaaclab.stair_verification import actor_digest, validate_complete_lane
from simulation.isaaclab.stair_slip_replay import verify_safe_archive

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "frozen-stair-condition-going-v2"
STUDENT_MODES = {"ppo_sample", "student_mean"}
GEOMETRIES = tuple(name for name in PILOT_GEOMETRY if name != "nominal")
PILOTS = (
    ("ascent065-robustness", "audit.json",
     "dc94edb5916ff5d6c52f2501427019eb899dfcdad3a32ba47a8c1c21435d353d",
     "a82f8a85f2c3d0d62e2bbbd0ce79c436d251337472b5239b19cc0179aaf89ab3"),
    ("descent100-robustness", "independent-audit.json",
     "58dbf9a95d611fb75aabff57a0b6b3827065403e1fae70666cb31a54f3af4f37",
     "eb2521a4167e4578749fdcae3ffa8c570a4ae0a416a19e66c263512e1eff28a6"),
)
HEIGHT_MM = {round(height * 1000) for height in HEIGHTS_M}


def utc():
    return datetime.now(timezone.utc).isoformat()


def safely_inside(root, path):
    location = path.resolve(strict=True)
    if not location.is_relative_to(root):
        raise ValueError(f"Evidence lies outside its run directory: {path}")
    return location


def atomic_json(path, value, *, replace=False):
    """Seal receipts on the same filesystem before publishing their names."""
    encoded = json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        if replace:
            temporary.replace(path)
        else:
            os.link(temporary, path)
        directory = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def consistent_json(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Existing frozen record differs: {path}")
    else:
        atomic_json(path, value)


def checkpoint_identity(path, expected):
    import torch

    if digest(path) != expected:
        raise ValueError(f"Frozen checkpoint digest changed: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    actor, log_std = checkpoint["mean_policy"], checkpoint["log_std"]
    if (log_std.shape != (29,) or not log_std.isfinite().all() or not log_std.exp().isfinite().all()
            or (log_std.exp() <= 0).any() or not all(tensor.isfinite().all() for tensor in actor.values())):
        raise ValueError("Student checkpoint has invalid actor weights or exploration scale")
    return actor_digest(actor), actor_digest(dict(actor, raw_action_log_std=log_std))


def case_id(behavior_sha, course, rise_mm, going_mm=None):
    if (len(behavior_sha) != 64 or any(char not in "0123456789abcdef" for char in behavior_sha)
            or course not in KINDS or rise_mm not in HEIGHT_MM):
        raise ValueError("Invalid fixed stair condition or behavior digest")
    if going_mm is None:  # Historical pilot identifier.
        return f"{course}-{rise_mm:03d}-{behavior_sha}"
    if going_mm / 1000 not in TRAIN_GOINGS_M:
        raise ValueError("Repeat source must identify the actual training tread depth")
    return f"{course}-{rise_mm:03d}-{going_mm:03d}-{behavior_sha}"


def repeat_geometry(name, going_mm):
    if going_mm is None:
        return PILOT_GEOMETRY[name]
    if name == "nominal":
        return .85, going_mm / 1000
    return (.8 if name.startswith("short-approach") else .9,
            .265 if name.endswith("short-going") else .285)


def seed_for(identity, label):
    return int(sha256(f"{PROTOCOL}/{identity}/{label}".encode()).hexdigest()[:15], 16)


def make_plan(source, identity, checkpoint):
    trials = []
    for block in range(4):
        arrangement = [("nominal", "ppo_sample")] * 8 + [("nominal", "student_mean")] * 2
        arrangement += [(geometry, "ppo_sample") for geometry in GEOMETRIES for _ in range(2)]
        arrangement += [(GEOMETRIES[(block * 2 + index) % 4], "student_mean") for index in range(2)]
        Random(seed_for(identity, f"scene-{block:02d}")).shuffle(arrangement)
        for slot, (geometry, mode) in enumerate(arrangement):
            identifier = f"{identity}/block-{block:02d}-lane-{slot:02d}"
            approach, going = repeat_geometry(geometry, source["going_mm"])
            trials.append(dict(
                id=identifier, block=block, slot=slot, geometry=geometry, policy_mode=mode,
                seed=seed_for(identity, identifier), course=source["course"], rise_mm=source["rise_mm"],
                approach_m=approach, going_m=going,
            ))
    plan = dict(
        schema=1, protocol=PROTOCOL, preregistered_utc=source["discovered_utc"],
        course=source["course"], rise_mm=source["rise_mm"], going_mm=source["going_mm"], checkpoint_sha256=source["checkpoint_sha256"],
        actor_sha256=source["actor_sha256"], behavior_sha256=source["behavior_sha256"],
        checkpoint_file=checkpoint.name, source_receipt_sha256=source["source_receipt_sha256"],
        scene_blocks=4, episodes_per_scene=20, trials=trials, gait_rule_id=GAIT_RULE_ID,
        design="Per fresh scene, eight sampled nominal, eight sampled balanced across four held-out geometries, "
               "two mean nominal and two mean held-out. Geometry changes first-riser distance and tread going.",
        reset="Original release reset. The four held-out geometries move the first riser and change tread going.",
        endpoint="Unchanged course horizon, actual ordered feet-only support, joint guards and one second bilateral stop.",
        analysis="Two-sided 95% Wilson intervals for the separately reported 32 sampled nominal and held-out trials. "
                 "Mean repeats are reproducibility controls. Each trial uses an independent seed for its Gaussian draws.",
        limitations=["Four shared PhysX/RTX scene blocks. The interval describes those fixed simulator conditions.",
                     "Held-out geometry describes only the four predefined variants.",
                     "Original training victories are excluded from the repeat denominators."],
    )
    validate_schedule(plan)
    return plan


def validate_schedule(plan):
    trials = plan["trials"]
    if (plan["scene_blocks"] != 4 or plan["episodes_per_scene"] != 20 or len(trials) != 80
            or len({trial["id"] for trial in trials}) != 80 or len({trial["seed"] for trial in trials}) != 80
            or len({(trial["course"], trial["rise_mm"]) for trial in trials}) != 1):
        raise ValueError("Unexpected fixed repeat design or duplicated trial identities")
    for index in range(4):
        rows = [trial for trial in trials if trial["block"] == index]
        if [trial["slot"] for trial in rows] != list(range(20)):
            raise ValueError("Fixed scene lane order must be contiguous")
        modes = Counter((trial["policy_mode"], trial["geometry"]) for trial in rows)
        if (modes["ppo_sample", "nominal"] != 8 or modes["student_mean", "nominal"] != 2
                or any(modes["ppo_sample", geometry] != 2 for geometry in GEOMETRIES)
                or sum(modes["student_mean", geometry] for geometry in GEOMETRIES) != 2):
            raise ValueError("Unequal sample budget within the fixed scene")
    for trial in trials:
        if tuple(repeat_geometry(trial["geometry"], plan.get("going_mm"))) != (trial["approach_m"], trial["going_m"]):
            raise ValueError("Trial geometry does not match the frozen stratum")
    means = Counter(trial["geometry"] for trial in trials
                    if trial["policy_mode"] == "student_mean" and trial["geometry"] != "nominal")
    if means != dict.fromkeys(GEOMETRIES, 2):
        raise ValueError("Unequal deterministic holdout replication")


def select_rows(plan, block):
    return [trial for trial in plan["trials"] if trial["block"] == block]


def verified_block(directory, plan_sha, checkpoint_sha, expected, behavior_sha, actor_sha):
    """Verify recorded all-trial policy assignments, dataset hash and real terminals."""
    result = block_result(directory, plan_sha, checkpoint_sha, expected)
    if result["actor_sha256"] != actor_sha:
        raise ValueError("Repeat block used different mean actor tensors")
    paths = {}
    for record in result["episodes"]:
        path = safely_inside(directory.resolve(), directory / record["archive"])
        if path not in paths:
            receipt = read(path)
            if (receipt["gait_rule_id"] != GAIT_RULE_ID or receipt["checkpoint_sha256"] != checkpoint_sha
                    or receipt["behavior_policy_sha256"] != behavior_sha
                    or receipt["policy_mode"] != "mixed_robustness" or receipt["status"] != "recorded"):
                raise ValueError("Repeat block was collected under a different policy or gait rule")
            dataset = safely_inside(path.parent, path.parent / receipt["dataset"]["path"])
            if digest(dataset) != receipt["dataset"]["sha256"]:
                raise ValueError("Repeat block data changes after sealing")
            verify_safe_archive(path, receipt)
            paths[path] = receipt
        lane = paths[path]["lanes"][record["slot"]]
        trial = expected[record["slot"]]
        if any(lane["behavior_provenance"].get(key) != value for key, value in trial.items()):
            raise ValueError("Archived lane differs from its assigned identity and seed")
        validate_complete_lane(lane, trial)
    return result


class Queue:
    """Preserve cursor, selected archived source and repeat progress across restarts."""

    def __init__(self, training, output, *, identity=checkpoint_identity):
        self.training = Path(training).resolve(strict=True)
        self.archive = self.training / "partial-traces"
        self.index = self.archive / "all-rollouts" / "index.jsonl"
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.folder = self.output / "cases"
        self.folder.mkdir(exist_ok=True)
        self.identity = identity
        self.worker_sha256 = digest(Path(__file__))
        self.db = sqlite3.connect(self.output / "queue.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS cursor (name TEXT PRIMARY KEY, inode TEXT, position INTEGER);
            CREATE TABLE IF NOT EXISTS archives (
                archive_sha TEXT PRIMARY KEY, entry TEXT NOT NULL, state TEXT NOT NULL,
                next_retry REAL NOT NULL DEFAULT 0, error TEXT
            );
            CREATE TABLE IF NOT EXISTS cases (
                case_id TEXT PRIMARY KEY, source TEXT NOT NULL, directory TEXT NOT NULL,
                state TEXT NOT NULL, error TEXT
            );
        """)

    def scan(self):
        if not self.index.exists():
            return
        with self.index.open("rb") as stream, self.db:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
            status = os.fstat(stream.fileno())
            inode = f"{status.st_dev}:{status.st_ino}"
            saved = self.db.execute("SELECT inode, position FROM cursor WHERE name='archive'").fetchone()
            if saved is not None and saved["inode"] == inode and saved["position"] <= status.st_size:
                stream.seek(saved["position"])
            while True:
                position = stream.tell()
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                try:
                    entry = json.loads(line)
                    winning = (entry.get("status") == "recorded" and entry.get("policy_mode") in STUDENT_MODES
                               and entry.get("outcomes", {}).get("complete", 0) > 0)
                except (TypeError, ValueError, AttributeError):
                    receipt = sha256(line).hexdigest()
                    self.db.execute("INSERT OR IGNORE INTO archives VALUES (?, ?, 'invalid', 0, ?)",
                                    (receipt, "{}", f"Invalid archive index row at byte {position}"))
                    continue
                if winning and isinstance(entry.get("receipt_sha256"), str):
                    self.db.execute("INSERT OR IGNORE INTO archives VALUES (?, ?, 'pending', 0, NULL)",
                                    (entry["receipt_sha256"], json.dumps(entry)))
            self.db.execute("""INSERT INTO cursor VALUES ('archive', ?, ?)
                            ON CONFLICT(name) DO UPDATE SET inode=excluded.inode, position=excluded.position""",
                            (inode, position))

    def seal_source(self, entry):
        receipt_path = safely_inside(self.archive.resolve(), self.archive / entry["receipt_path"])
        if digest(receipt_path) != entry["receipt_sha256"]:
            raise ValueError("Training receipt content does not match index digest")
        receipt = read(receipt_path)
        mode = receipt.get("policy_mode")
        checkpoint_sha = receipt.get("checkpoint_sha256")
        behavior_sha = receipt.get("behavior_policy_sha256")
        if (receipt.get("status") != "recorded" or receipt.get("archive_kind") != "all_started_episodes"
                or receipt.get("gait_rule_id") != GAIT_RULE_ID or mode not in STUDENT_MODES
                or mode != entry["policy_mode"] or checkpoint_sha != entry["checkpoint_sha256"]
                or behavior_sha != entry["behavior_policy_sha256"]):
            raise ValueError("Winning source and immutable student archive entry disagree")
        if not checkpoint_sha:
            raise ValueError("Complete source lacks an exact student checkpoint digest")
        checkpoint = receipt.get("checkpoint_path") or self.training / "trace-checkpoints" / f"{checkpoint_sha}.pt"
        checkpoint = safely_inside(self.training, Path(checkpoint))
        actor_sha, gaussian_sha = self.identity(checkpoint, checkpoint_sha)
        if behavior_sha != (gaussian_sha if mode == "ppo_sample" else actor_sha):
            raise ValueError("Recorded actor or Gaussian fingerprint differs from actual checkpoint tensors")
        dataset = safely_inside(receipt_path.parent, receipt_path.parent / receipt["dataset"]["path"])
        if (digest(dataset) != receipt["dataset"]["sha256"]
                or receipt["dataset"]["sha256"] != entry["dataset_sha256"]):
            raise ValueError("Winning training streams do not match their sealed digest")
        won = [lane for lane in receipt["lanes"] if lane["outcome"] == "complete"]
        if len(won) != entry["outcomes"]["complete"]:
            raise ValueError("Indexed victories differ from the observed lane terminations")
        verify_safe_archive(receipt_path, receipt)
        discovered = utc()
        new_cases = []
        for lane in won:
            course, height = lane["course"], round(lane["rise_m"] * 1000)
            going = lane["course_geometry"]["geometry"]["going_m"]
            if going not in TRAIN_GOINGS_M:
                raise ValueError("Source tread depth is outside the training grid")
            going_mm = round(going * 1000)
            key = case_id(gaussian_sha, course, height, going_mm)
            if not validate_complete_lane(lane, dict(id=key, course=course, rise_mm=height, going_m=going)):
                raise ValueError("Indexed complete lane lacks current guarded finish evidence")
            source = dict(
                schema=1, discovered_utc=discovered, course=course, rise_mm=height, going_mm=going_mm,
                actor_sha256=actor_sha, behavior_sha256=gaussian_sha, checkpoint_sha256=checkpoint_sha,
                checkpoint_source=str(checkpoint), source_receipt=str(receipt_path),
                source_receipt_sha256=entry["receipt_sha256"], source_slot=lane["slot"],
                source_run_id=receipt["run_id"], source_policy_mode=mode,
                gait_rule_id=GAIT_RULE_ID, source_dataset_sha256=entry["dataset_sha256"],
            )
            new_cases.append((key, source, self.folder / key))
        for case in new_cases:
            self.insert_case(*case)

    def ingest(self):
        work = self.db.execute("""SELECT * FROM archives WHERE state='pending' AND next_retry<=?
                                ORDER BY rowid""", (time(),)).fetchall()
        for row in work:
            with self.db:
                try:
                    self.seal_source(json.loads(row["entry"]))
                except OSError as exc:
                    state, wait, error = "pending", time() + 30., str(exc)
                except (KeyError, ValueError, TypeError, RuntimeError, EOFError, UnpicklingError) as exc:
                    state, wait, error = "invalid", 0., str(exc)
                else:
                    state, wait, error = "indexed", 0., None
                self.db.execute("UPDATE archives SET state=?, next_retry=?, error=? WHERE archive_sha=?",
                                (state, wait, error, row["archive_sha"]))

    def insert_case(self, key, source, directory, state="queued"):
        self.db.execute("INSERT OR IGNORE INTO cases VALUES (?, ?, ?, ?, NULL)",
                        (key, json.dumps(source, sort_keys=True), str(directory), state))

    def state(self, key, value, error=None):
        with self.db:
            self.db.execute("UPDATE cases SET state=?, error=? WHERE case_id=?", (value, error, key))

    def next_case(self):
        return self.db.execute("""SELECT * FROM cases WHERE state IN ('queued','running')
                                ORDER BY rowid LIMIT 1""").fetchone()

    def report(self, active):
        by_state = dict(self.db.execute("SELECT state, count(*) FROM cases GROUP BY state").fetchall())
        index_state = dict(self.db.execute("SELECT state, count(*) FROM archives GROUP BY state").fetchall())
        position = self.db.execute("SELECT position FROM cursor WHERE name='archive'").fetchone()
        atomic_json(self.output / "status.json", dict(
            updated_utc=utc(), pid=os.getpid(), archive_byte_offset=position["position"] if position else 0,
            cases=by_state, archive_receipts=index_state, active=active, optimizer_updates=0,
            worker_sha256=self.worker_sha256,
        ), replace=True)

    def import_pilots(self):
        for folder, audit_name, plan_sha, audit_sha in PILOTS:
            directory = self.training.parent / "gait-rule" / folder
            plan_path, audit_path = directory / "plan.json", directory / audit_name
            if digest(plan_path) != plan_sha or digest(audit_path) != audit_sha:
                raise ValueError(f"Existing pilot plan or audited results changed: {directory}")
            plan, audit = read(plan_path), read(audit_path)
            validate_schedule(plan)
            checkpoint_sha = plan["checkpoint_sha256"]
            if (audit["plan_sha256"] != plan_sha or audit["checkpoint_sha256"] != checkpoint_sha
                    or audit["audited_trials"] != 80 or [row["trial"] for row in audit["trials"]] != plan["trials"]):
                raise ValueError(f"Existing pilot does not preserve all 80 predetermined identities: {directory}")
            actor_sha, gaussian_sha = self.identity(directory / plan["checkpoint_file"], checkpoint_sha)
            for block in range(4):
                result = verified_block(directory / f"block-{block:02d}", plan_sha, checkpoint_sha,
                                        select_rows(plan, block), gaussian_sha, actor_sha)
                observed = [row["outcome"] for row in result["episodes"]]
                if [row["outcome"] for row in audit["trials"] if row["trial"]["block"] == block] != observed:
                    raise ValueError(f"Audit and existing recorded outcomes disagree: {directory}")
            trial = plan["trials"][0]
            source = dict(
                schema=1, course=trial["course"], rise_mm=trial["rise_mm"], checkpoint_sha256=checkpoint_sha,
                actor_sha256=actor_sha, behavior_sha256=gaussian_sha, prior_audit=str(audit_path),
                prior_audit_sha256=audit_sha, prior_plan_sha256=plan_sha, discovered_utc=utc(),
            )
            with self.db:
                self.insert_case(case_id(gaussian_sha, trial["course"], trial["rise_mm"]), source, directory, "complete")


def prepare_case(record):
    source = json.loads(record["source"])
    directory = Path(record["directory"])
    directory.mkdir(exist_ok=True)
    checkpoint = directory / "behavior.pt"
    if not checkpoint.exists():
        os.link(source["checkpoint_source"], checkpoint)
    if digest(checkpoint) != source["checkpoint_sha256"]:
        raise ValueError(f"Case checkpoint failed its frozen digest: {checkpoint}")
    plan = make_plan(source, record["case_id"], checkpoint)
    consistent_json(directory / "source.json", source)
    consistent_json(directory / "plan.json", plan)
    return source, directory, plan, digest(directory / "plan.json")


def find_completed(directory, block, plan_sha, source, trials):
    valid = []
    for attempt in (1, 2):
        path = attempt_directory(directory, block, attempt)
        if (path / "result.json").exists():
            valid.append((path, verified_block(path, plan_sha, source["checkpoint_sha256"], trials,
                                               source["behavior_sha256"], source["actor_sha256"])))
    if len(valid) > 1:
        raise ValueError("Both attempts produced full results for one preregistered scene")
    return valid[0] if valid else None


def attempt_for(directory, block):
    """Return the next unstarted attempt. A recorded-but-unpublished block needs review."""
    for attempt in (1, 2):
        path = attempt_directory(directory, block, attempt)
        log = directory / f"{path.name}.log"
        if not path.exists() and not log.exists():
            return attempt, log
        for receipt_path in (path / "traces" / "all-rollouts").glob("*/receipt.json"):
            if read(receipt_path)["status"] == "recorded":
                raise ValueError(f"Recorded block has no terminal manifest and cannot be rerun: {path}")
    return None


def leading_tread_contacts(receipt, physics, slots, ticks, normal_loads):
    """Record first top-face contact and its valid 40 ms sample in each flight."""
    import numpy as np

    surfaces = receipt["surface_names"]
    feature = receipt["foot_surface_load_features"].index("top_normal_n")
    dt = receipt["physics_dt_s"]
    contacts = {}
    for lane in receipt["lanes"]:
        course, slot = lane["course"], lane["slot"]
        indices = np.flatnonzero(slots == slot)
        lane_ticks = ticks[indices]
        if not np.array_equal(lane_ticks, np.arange(1, lane["accepted_ticks"] + 1)):
            raise ValueError(f"Incomplete accepted contact clock in lane {slot}: {physics}")
        if course == "continuous":
            flights = (("ascent", "iic_tread_1"), ("descent", "iic_down_tread_1"))
        else:
            flights = (("ascent" if course == "up" else "descent", "iic_tread_1"),)
        result = {}
        for phase, surface in flights:
            loads = normal_loads[indices, :, surfaces.index(surface), feature]
            hits = np.flatnonzero((loads > 0.).any(axis=1))
            if not len(hits):
                result[phase] = None
                continue
            first = hits[0]
            after = first + round(.04 / dt)

            def contact(row):
                return dict(accepted_tick=int(lane_ticks[row]), time_s=float(lane_ticks[row] * dt),
                            top_normal_load_n=loads[row].tolist())

            result[phase] = dict(surface=surface, touchdown=contact(first),
                                 plus_40ms=contact(after) if after < len(indices) else None)
        contacts[slot] = result
    return contacts


def episode_evidence(path):
    import numpy as np

    receipt = read(path)
    dataset = safely_inside(path.parent, path.parent / receipt["dataset"]["path"])
    with np.load(dataset, allow_pickle=False) as archive:
        if "physics_slot" in archive:
            slots, ticks = archive["physics_slot"], archive["physics_accepted_tick"]
            normal_loads = archive["physics_foot_surface_load"]
        else:
            slots = ticks = np.empty(0, dtype=np.int64)
            normal_loads = np.empty((0, 2, len(receipt["surface_names"]), len(receipt["foot_surface_load_features"])))
        contacts = leading_tread_contacts(receipt, dataset, slots, ticks, normal_loads)
    evidence = {}
    for lane in receipt["lanes"]:
        slot, support = lane["slot"], lane["support"]
        evidence[slot] = dict(
            support=support, terminal_cause=lane["terminal_cause"],
            ascent_levels=support["ascent_levels"], descent_levels=support["descent_levels"],
            upper_supported=support["upper_support_s"] is not None,
            upper_crossed=support["upper_crossed_s"] is not None,
            stopped_s=support["stopped_s"], stopped_for_required_duration=support["stopped_s"] >= HOLD_STEPS * PHYSICS_DT,
            first_tread_contact=contacts[slot],
        )
    return evidence


def cohort_outcomes(rows, *, interval):
    record = outcomes(rows, interval=interval)
    phases = sorted({phase for row in rows for phase in row["first_tread_contact"]})
    record.update(
        descent_levels=dict(Counter(row["descent_levels"] for row in rows)),
        upper_supported=sum(row["upper_supported"] for row in rows),
        upper_crossed=sum(row["upper_crossed"] for row in rows),
        stopped_for_required_duration=sum(row["stopped_for_required_duration"] for row in rows),
        first_tread_contact={phase: {
            "observed": sum(row["first_tread_contact"][phase] is not None for row in rows),
            "observed_plus_40ms": sum((row["first_tread_contact"][phase] or {}).get("plus_40ms") is not None
                                      for row in rows),
        } for phase in phases},
    )
    return record


def publish(directory, source, plan, plan_sha, completed):
    episodes, archives = [], {}
    for (block_path, result), block in zip(completed, range(4)):
        for episode, trial in zip(result["episodes"], select_rows(plan, block)):
            receipt_path = safely_inside(block_path.resolve(), block_path / episode["archive"])
            if receipt_path not in archives:
                archives[receipt_path] = episode_evidence(receipt_path)
            observed = archives[receipt_path][episode["slot"]]
            episodes.append(dict(episode, **observed, archive=str(receipt_path), trial=trial))
    if len(episodes) != 80:
        raise ValueError("Cannot publish a partial condition cohort")
    status = dict(
        schema=1, protocol=PROTOCOL, status="complete", finished_utc=utc(), optimizer_updates=0,
        course=source["course"], rise_mm=source["rise_mm"], going_mm=source["going_mm"], checkpoint_sha256=source["checkpoint_sha256"],
        behavior_sha256=source["behavior_sha256"], actor_sha256=source["actor_sha256"], plan_sha256=plan_sha,
        source_receipt=source["source_receipt"], source_receipt_sha256=source["source_receipt_sha256"],
        source_slot=source["source_slot"], episodes=episodes, limitations=plan["limitations"],
    )
    for mode, name in (("ppo_sample", "sampled"), ("student_mean", "student_mean")):
        for cohort in ("nominal", "heldout"):
            rows = [row for row in episodes if row["trial"]["policy_mode"] == mode
                    and (row["trial"]["geometry"] == "nominal") == (cohort == "nominal")]
            status[f"{name}_{cohort}"] = cohort_outcomes(rows, interval=mode == "ppo_sample")
    atomic_json(directory / "summary.json", status)


def advance(queue, lock, *, run=subprocess.Popen, slot_fds=()):
    record = queue.next_case()
    if record is None:
        return None
    key = record["case_id"]
    try:
        source, directory, plan, plan_sha = prepare_case(record)
        completed = []
        for block in range(4):
            done = find_completed(directory, block, plan_sha, source, select_rows(plan, block))
            if done is not None:
                completed.append(done)
                continue
            next_attempt = attempt_for(directory, block)
            if next_attempt is None:
                raise ValueError(f"Both identical infrastructure attempts failed for scene {block}")
            attempt, log = next_attempt
            command = [
                sys.executable, "-u", "-m", "simulation.isaaclab.stair_robustness",
                "--diagnostic-plan", str(directory / "plan.json"), "--plan-sha", plan_sha,
                "--block", str(block), "--attempt", str(attempt), "--headless", "--enable_cameras", "--device", "cuda:0",
            ]
            with log.open("xb") as stream:
                worker = run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                             pass_fds=(lock.fileno(), *slot_fds))
            queue.state(key, "running")
            active = dict(case_id=key, block=block, attempt=attempt, pid=worker.pid, log=str(log))
            print(json.dumps(dict(event="repeat_started", **active)), flush=True)
            return worker, active
        summary = directory / "summary.json"
        if not summary.exists():
            publish(directory, source, plan, plan_sha, completed)
        else:
            written = read(summary)
            if (written["plan_sha256"] != plan_sha or written["checkpoint_sha256"] != source["checkpoint_sha256"]
                    or written["status"] != "complete" or len(written["episodes"]) != 80):
                raise ValueError("Interrupted publication left a conflicting summary")
        queue.state(key, "complete")
        print(json.dumps(dict(event="repeat_complete", case_id=key, summary=str(summary))), flush=True)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        queue.state(key, "blocked", str(exc))
        print(json.dumps(dict(event="repeat_blocked", case_id=key, error=str(exc))), flush=True)
    return None


def advance_with_simulator_slot(queue, lock, slot_path, minimum_free_mib):
    if slot_path is None:
        return advance(queue, lock)
    if queue.next_case() is None:
        return None
    with slot_path.open("a") as slot:
        try:
            fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        if minimum_free_mib:
            try:
                free = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=memory.free",
                                                "--format=csv,noheader,nounits"], text=True)
                if int(free.strip()) < minimum_free_mib:
                    return None
            except (OSError, subprocess.CalledProcessError, ValueError) as exc:
                print(json.dumps(dict(event="repeat_gpu_query_failed", error=str(exc))), flush=True)
                return None
        # The child inherits the slot until it exits, even if the dispatcher restarts.
        return advance(queue, lock, slot_fds=(slot.fileno(),))


def follow(training, *, once=False, scan_interval=5., slot_path=None, minimum_free_mib=0):
    if not Path("/.dockerenv").exists():
        raise RuntimeError("Use the installed stair simulation container")
    training = training.resolve(strict=True)
    output = training.parent / "reliability" / "condition-repeats"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".worker.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("A condition-repeat worker or its evaluator child owns this run") from exc
        queue = Queue(training, output)
        manifest = read(training / "manifest.json")
        if manifest.get("gait_rule_id") != GAIT_RULE_ID:
            raise ValueError("Run condition repeats with the training phase's own gait rules")
        if GAIT_RULE_ID == "foot-support-forward-v1":
            queue.import_pilots()
        child = active = None
        while True:
            queue.scan()
            queue.ingest()
            if once:
                queue.report(None)
                return
            if child is not None and child.poll() is not None:
                atomic_json(Path(active["log"]).with_suffix(".exit.json"), dict(
                    **active, returned_utc=utc(), returncode=child.returncode,
                ))
                child = active = None
            if child is None:
                work = advance_with_simulator_slot(queue, lock, slot_path, minimum_free_mib)
                if work is not None:
                    child, active = work
            queue.report(active)
            sleep(scan_interval)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--follow", type=Path, required=True, metavar="TRAINING")
    parser.add_argument("--scan-only", action="store_true", help="Review sealed queue evidence without launching GPU work")
    parser.add_argument("--simulator-slot", type=Path, help="Share an evaluator admission lock with other GPU jobs")
    parser.add_argument("--minimum-free-mib", type=int, default=0, help="Free GPU memory required to enter the slot")
    args = parser.parse_args()
    if args.minimum_free_mib < 0 or (args.minimum_free_mib and args.simulator_slot is None):
        parser.error("A nonzero memory threshold requires a simulator slot and a positive MiB count")
    follow(args.follow, once=args.scan_only, slot_path=args.simulator_slot, minimum_free_mib=args.minimum_free_mib)


if __name__ == "__main__":
    main()

