# Author: Codex (IIC)
"""CPU-only verification of the recurring condition queue and its retry boundaries."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import fcntl
import json
import unittest
from unittest.mock import patch

import numpy as np

from simulation.isaaclab.stair_condition_repeats import (
    GAIT_RULE_ID, Queue, advance, advance_with_simulator_slot, attempt_directory, case_id, cohort_outcomes, digest, leading_tread_contacts,
    make_plan, prepare_case, validate_schedule,
)
from simulation.isaaclab.stair_course import Course, HOLD_STEPS, PHYSICS_DT, SUPPORT_STEPS
from simulation.isaaclab.stair_slip import LoadedFootSlip
from simulation.isaaclab.stair_slip_replay import LOAD_FEATURES
from simulation.isaaclab.stair_verification import validate_complete_lane

ACTOR = "a" * 64
BEHAVIOR = "b" * 64
OTHER_BEHAVIOR = "c" * 64


def write_completed_ascent(course, payload):
    """Construct an ordered, slip-free support sequence followed by the bilateral stop."""
    steps = len(course.up_treads)
    accepted = steps * SUPPORT_STEPS + HOLD_STEPS
    ticks = np.arange(1, accepted + 1)
    names = list(course.surface_names)
    loads = np.zeros((accepted, 2, len(names), 3))
    poses = np.zeros((accepted, 7))
    poses[:, 3] = 1.
    supports = []
    for level, name in enumerate(course.up_treads):
        start = level * SUPPORT_STEPS
        end = start + SUPPORT_STEPS
        foot = level % 2
        loads[start:end, foot, names.index(name), :2] = 100.
        box = next(b for b in course.boxes if b["name"] == name)
        poses[start:end, 0] = box["pos"][0]
        poses[start:end, 2] = (level + 1) * course.rise_m + .75
        row = [None, None]
        row[foot] = end * PHYSICS_DT
        supports.append(row)
    loads[-HOLD_STEPS:, :, names.index("iic_landing"), :2] = 100.
    poses[-HOLD_STEPS:, 0] = course.truth["finish_x_m"] + .01
    poses[-HOLD_STEPS:, 2] = course.truth["landing_z_m"] + .75
    if payload is not None:
        np.savez_compressed(payload, physics_slot=np.zeros(accepted, dtype=int), physics_accepted_tick=ticks,
                            physics_foot_surface_load=loads, physics_foot_pose=np.repeat(poses[:, None], 2, axis=1),
                            physics_torso_pose=poses, physics_torso_vel=np.zeros((accepted, 6)),
                            physics_forbidden_normal_n=np.zeros(accepted), physics_route_exit=np.zeros(accepted, dtype=bool),
                            physics_nonfoot_upward_load_by_link=np.zeros((accepted, 1)), physics_action_tick=ticks,
                            action_slot=np.zeros(accepted, dtype=int), action_command=np.zeros((accepted, 3)),
                            action_episode_tick=ticks)
    monitor = LoadedFootSlip()
    for tick, foot_loads in zip(ticks, loads.sum(axis=2), strict=True):
        monitor.observe(int(tick), foot_loads[:, 1], foot_loads[:, 2], 50.)
    return dict(outcome="complete", gait_rule_id=GAIT_RULE_ID, gait_checked_ticks=accepted, accepted_steps=accepted,
                forbidden_contact=None, contact_balance_route_checked_ticks=accepted, route_exit_observed=False,
                min_torso_upright=1., stopped_s=1., ascent_levels=steps, descent_levels=0, gait_violation=None,
                support_threshold_n=50., ascent_support_times_s=supports, descent_support_times_s=[],
                upper_support_s=None, upper_crossed_s=None, **monitor.report())


class ConditionRepeatsTest(unittest.TestCase):
    def setUp(self):
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.training = self.root / "training"
        self.training.mkdir()
        self.training_pins = self.training / "trace-checkpoints"
        self.training_pins.mkdir()
        self.output = self.root / "condition-repeats"
        self.queue = self.open_queue()
        self.addCleanup(self.queue.db.close)
        self.queue.index.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint = self.training_pins / "first.pt"
        self.checkpoint.write_bytes(b"test placeholder for first frozen checkpoint")
        self.other_checkpoint = self.training_pins / "different-exploration.pt"
        self.other_checkpoint.write_bytes(b"test placeholder for another checkpoint with the same mean")

    def open_queue(self):
        def fake_identity(path, expected):
            self.assertEqual(digest(path), expected)
            return ACTOR, OTHER_BEHAVIOR if path.name == "different-exploration.pt" else BEHAVIOR

        return Queue(self.training, self.output, identity=fake_identity)

    def fixture(self, name, *, mode="ppo_sample", rise=.065, going=.275, checkpoint=None, link_dataset=True):
        checkpoint = checkpoint or self.checkpoint
        data = self.queue.index.parent / name
        data.mkdir()
        payload = data / "episodes.npz"
        course = Course("up", rise, going_m=going)
        support = write_completed_ascent(course, payload if link_dataset else None)
        dataset_digest = digest(payload) if link_dataset else "e" * 64
        source = data / "receipt.json"
        policy_sha = ACTOR if mode != "ppo_sample" else (OTHER_BEHAVIOR if checkpoint == self.other_checkpoint else BEHAVIOR)
        lane = dict(course="up", rise_m=rise, going_m=going, course_geometry=course.metadata(), slot=0,
                    outcome="complete", accepted_ticks=support["accepted_steps"], gait_rule_id=GAIT_RULE_ID,
                    stream_rows=dict(physics=support["accepted_steps"]), support=support)
        source.write_text(json.dumps(dict(
            status="recorded", archive_kind="all_started_episodes", gait_rule_id=GAIT_RULE_ID,
            policy_mode=mode, checkpoint_sha256=digest(checkpoint), behavior_policy_sha256=policy_sha,
            checkpoint_path=str(checkpoint), run_id=name, lanes=[lane],
            physics_dt_s=PHYSICS_DT, surface_names=course.surface_names, foot_surface_load_features=LOAD_FEATURES,
            dataset=dict(path="episodes.npz", sha256=dataset_digest),
        )))
        return dict(status="recorded", policy_mode=mode, checkpoint_sha256=digest(checkpoint),
                    behavior_policy_sha256=policy_sha, receipt_path=str(source.relative_to(self.queue.archive)),
                    receipt_sha256=digest(source), dataset_sha256=dataset_digest, outcomes=dict(complete=1))

    def append(self, *entries):
        with self.queue.index.open("ab") as stream:
            for entry in entries:
                stream.write(json.dumps(entry).encode() + b"\n")

    def test_fixed_sampling_is_balanced_and_independent_of_actor_history(self):
        self.append(self.fixture("first"))
        self.queue.scan()
        self.queue.ingest()
        record = self.queue.next_case()
        source = json.loads(record["source"])
        checkpoint = Path(source["checkpoint_source"])
        plan_a = make_plan(source, record["case_id"], checkpoint)
        plan_b = make_plan(source, record["case_id"], checkpoint)
        plan_c = make_plan(source, case_id(OTHER_BEHAVIOR, "up", 65, 275), checkpoint)
        self.assertEqual(plan_a, plan_b)
        validate_schedule(plan_a)
        self.assertEqual(len(plan_a["trials"]), 80)
        self.assertEqual({t["going_m"] for t in plan_a["trials"]}, {.265, .275, .285})
        self.assertFalse({r["seed"] for r in plan_a["trials"]} & {r["seed"] for r in plan_c["trials"]})
        self.assertEqual(sum(t["policy_mode"] == "ppo_sample" for t in plan_a["trials"]), 64)
        self.assertEqual(sum(t["policy_mode"] == "student_mean" for t in plan_a["trials"]), 16)

    def test_cursor_restart_duplicate_modes_new_actor_and_new_condition(self):
        first = self.fixture("first")
        second = self.fixture("same-actor-mean", mode="student_mean")
        new_gaussian = self.fixture("same-mean-new-variance", checkpoint=self.other_checkpoint)
        same_actor_new_height = self.fixture("height-100", rise=.100)
        skipped = [self.fixture("teacher", mode="teacher_mean"),
                   self.fixture("challenger", mode="recovery_candidate_mean")]
        self.append(first, second, first, *skipped)
        partial = json.dumps(new_gaussian).encode()
        with self.queue.index.open("ab") as stream:
            stream.write(partial[:30])
        self.queue.scan()
        self.queue.ingest()
        record = self.queue.next_case()
        self.assertEqual(record["case_id"], case_id(BEHAVIOR, "up", 65, 275))
        self.assertEqual(json.loads(record["source"])["source_run_id"], "first")
        self.queue.state(record["case_id"], "complete")
        self.assertIsNone(self.queue.next_case())
        restarted = self.open_queue()
        self.addCleanup(restarted.db.close)
        with restarted.index.open("ab") as stream:
            stream.write(partial[30:] + b"\n")
        self.append(same_actor_new_height, self.fixture("new-going", going=.25))
        restarted.scan()
        restarted.ingest()
        records = restarted.db.execute("SELECT case_id, state FROM cases ORDER BY rowid").fetchall()
        self.assertEqual([tuple(row) for row in records], [
            (case_id(BEHAVIOR, "up", 65, 275), "complete"),
            (case_id(OTHER_BEHAVIOR, "up", 65, 275), "queued"),
            (case_id(BEHAVIOR, "up", 100, 275), "queued"),
            (case_id(BEHAVIOR, "up", 65, 250), "queued"),
        ])
        self.assertEqual(restarted.db.execute("SELECT position FROM cursor").fetchone()[0], restarted.index.stat().st_size)

    def test_bad_source_bytes_are_not_reported_as_trials(self):
        first = self.fixture("mismatch")
        artifact = self.queue.archive / first["receipt_path"]
        artifact.write_text("{}")
        missing = self.fixture("temporarily-missing", link_dataset=False)
        self.append(first, missing)
        self.queue.scan()
        self.queue.ingest()
        self.assertIsNone(self.queue.next_case())
        entries = self.queue.db.execute("SELECT state,error FROM archives ORDER BY rowid").fetchall()
        self.assertEqual([entry["state"] for entry in entries], ["invalid", "pending"])
        self.assertTrue(all(entry["error"] for entry in entries))

    def test_one_infrastructure_retry_and_no_replay_of_unpublished_recorded_block(self):
        self.append(self.fixture("first"), self.fixture("waiting-next-case", rise=.100))
        self.queue.scan()
        self.queue.ingest()
        commands = []

        def fake_spawn(command, **kwargs):
            commands.append((command, kwargs["pass_fds"]))
            return SimpleNamespace(pid=1201)

        with (self.output / "test-worker.lock").open("a+") as lock:
            _, first = advance(self.queue, lock, run=fake_spawn)
            self.assertEqual(first["attempt"], 1)
            self.assertEqual(commands[0][1], (lock.fileno(),))
            self.assertFalse((Path(first["log"]).parent / "summary.json").exists())
            _, second = advance(self.queue, lock, run=fake_spawn)
            self.assertEqual(second["attempt"], 2)
            directory = Path(second["log"]).parent
            archive = attempt_directory(directory, 0, 2) / "traces" / "all-rollouts" / "sealed"
            archive.mkdir(parents=True)
            (archive / "receipt.json").write_text('{"status":"recorded"}')
            self.assertIsNone(advance(self.queue, lock, run=fake_spawn))
            self.assertEqual(len(commands), 2)
            records = self.queue.db.execute("SELECT state,error FROM cases ORDER BY rowid").fetchall()
            self.assertEqual([row["state"] for row in records], ["blocked", "queued"])
            self.assertIn("cannot be rerun", records[0]["error"])
            self.assertFalse((directory / "summary.json").exists())

    def test_prepared_source_and_plan_are_identical_after_restart(self):
        self.append(self.fixture("first"))
        self.queue.scan()
        self.queue.ingest()
        case = self.queue.next_case()
        _, directory, plan_before, hash_before = prepare_case(case)
        restarted = self.open_queue()
        self.addCleanup(restarted.db.close)
        _, same_directory, plan_after, hash_after = prepare_case(restarted.next_case())
        self.assertEqual((directory, plan_before, hash_before), (same_directory, plan_after, hash_after))
        self.assertEqual((directory / "behavior.pt").stat().st_ino, self.checkpoint.stat().st_ino)

    def test_repeat_archive_depth_must_match_the_plan_and_any_duplicate(self):
        source = self.fixture("repeat")
        lane = json.loads((self.queue.archive / source["receipt_path"]).read_text())["lanes"][0]
        trial = dict(id="repeat-0", course="up", rise_mm=65, going_m=.275)
        del lane["going_m"]  # Mixed-policy repeat receipts store geometry on the course.
        self.assertTrue(validate_complete_lane(lane, trial))
        with self.assertRaisesRegex(ValueError, "Course in archive differs"):
            validate_complete_lane(lane, dict(trial, going_m=.265))
        lane["going_m"] = .265
        with self.assertRaisesRegex(ValueError, "Course in archive differs"):
            validate_complete_lane(lane, trial)

    def test_busy_or_low_memory_simulator_slot_does_not_consume_an_attempt(self):
        self.append(self.fixture("repeat"))
        self.queue.scan()
        self.queue.ingest()
        slot = self.output / "gpu.lock"
        module = "simulation.isaaclab.stair_condition_repeats"
        with (self.output / "worker.lock").open("a") as worker, patch(module + ".advance") as run:
            with slot.open("a") as held:
                fcntl.flock(held, fcntl.LOCK_EX)
                self.assertIsNone(advance_with_simulator_slot(self.queue, worker, slot, 23000))
            with patch(module + ".subprocess.check_output", return_value="21000"):
                self.assertIsNone(advance_with_simulator_slot(self.queue, worker, slot, 23000))
            run.assert_not_called()
            self.assertEqual(self.queue.next_case()["state"], "queued")
            with patch(module + ".subprocess.check_output", return_value="30000"):
                advance_with_simulator_slot(self.queue, worker, slot, 23000)
            self.assertEqual(len(run.call_args.kwargs["slot_fds"]), 1)

    def test_continuous_contact_failure_and_progress_remain_distinct(self):
        import numpy as np

        receipt = dict(surface_names=["iic_tread_1", "iic_down_tread_1"], foot_surface_load_features=["top_normal_n"],
                       physics_dt_s=.002, lanes=[dict(slot=0, course="continuous", accepted_ticks=30),
                                                dict(slot=1, course="continuous", accepted_ticks=0)])
        loads = np.zeros((30, 2, 2, 1))
        loads[1, 0, 0, 0] = 19.
        loads[25, 1, 1, 0] = 23.
        got = leading_tread_contacts(receipt, "test", np.zeros(30, dtype=int), np.arange(1, 31), loads)
        self.assertEqual(got[0]["ascent"]["touchdown"]["accepted_tick"], 2)
        self.assertEqual(got[0]["ascent"]["plus_40ms"]["accepted_tick"], 22)
        self.assertIsNone(got[0]["descent"]["plus_40ms"])
        self.assertEqual(got[1], dict(ascent=None, descent=None))
        group = cohort_outcomes([
            dict(outcome="course_exit", ascent_levels=4, descent_levels=1, upper_supported=True,
                 upper_crossed=True, stopped_for_required_duration=False, first_tread_contact=got[0]),
            dict(outcome="hardware_limit_exceeded", ascent_levels=0, descent_levels=0, upper_supported=False,
                 upper_crossed=False, stopped_for_required_duration=False, first_tread_contact=got[1]),
        ], interval=True)
        self.assertEqual(group["descent_levels"], {1: 1, 0: 1})
        self.assertEqual(group["upper_crossed"], 1)
        self.assertEqual(group["stopped_for_required_duration"], 0)
        self.assertEqual(group["first_tread_contact"]["descent"], dict(observed=1, observed_plus_40ms=0))


if __name__ == "__main__":
    unittest.main()

