# Author: Codex (IIC)
"""Record accepted support prefixes with matching policy, depth, and physics clocks."""
from collections import defaultdict
from errno import ENOSPC
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from shutil import rmtree
import sys
from tempfile import mkdtemp

import numpy as np

from simulation.isaaclab.stair_command import ASCENT_SWEEP_EVAL, OPERATOR_ONLY_EVAL, OBSERVED_SWING_EVAL, PLANTED_RESTART_EVAL
from simulation.isaaclab.stair_course import PHYSICS_DT, POLICY_STEPS, SUPPORT_STEPS, WEIGHTS, common_gait_rule
from simulation.isaaclab.stair_random_command import WAYPOINT_MODES
from simulation.isaaclab.stair_heading_reward import HEADING_TERMS
from simulation.isaaclab.stair_heading_phase import heading_spec
from simulation.isaaclab.stair_disk_recovery import measured_archive_write, note_archive_failure
from simulation.isaaclab.stair_episode_archive import require_archive_space, restore_depth_history, write_episode_archive
from simulation.isaaclab.stair_policy import DEPTH_HZ, PHYSICS_HZ
from simulation.isaaclab.stair_smoke import json_value


TARGET_FIELDS = ("mapped_target", "position_target", "applied_target")
CONTACT_FEATURES = ("normal_n", "point_x_m", "point_y_m", "point_z_m", "normal_x", "normal_y", "normal_z", "separation_m")


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _save_json(path, value):
    payload = json.dumps(json_value(value), sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    with measured_archive_write(path.parent, len(payload)), path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(payload).hexdigest()


def _save_npz(path, arrays):
    bytes_needed = sum(value.nbytes for value in arrays.values())
    require_archive_space(path.parent, bytes_needed)
    with measured_archive_write(path.parent, bytes_needed), path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    return _sha(path)


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value).copy()


def _policy_sha(net, log_std):
    digest = sha256()
    state = dict(net.state_dict())
    if log_std is not None:
        state["raw_action_log_std"] = log_std
    for name, tensor in sorted(state.items()):
        value = _numpy(tensor)
        digest.update(json.dumps((name, value.dtype.str, value.shape)).encode() + b"\0")
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


class _Journal:
    """Spill bounded column batches to a run-owned temporary directory."""

    def __init__(self, directory, name, limit):
        self.directory, self.name, self.limit = directory, name, limit
        self.columns = defaultdict(list)
        self.pending = 0
        self.files = []
        self.rows = 0
        self.slot_rows = defaultdict(int)
        self.layout = {}
        self.pending_bytes = 0

    def append(self, slot, **columns):
        if not len(slot):
            return
        converted = {name: _numpy(value) for name, value in dict(slot=slot, **columns).items()}
        layout = {name: (values.dtype, values.shape[1:]) for name, values in converted.items()}
        if self.layout and layout != self.layout:
            raise RuntimeError(f"Stair trace stream shape changed within {self.name}")
        self.layout = layout
        for name, values in converted.items():
            if len(values) != len(slot):
                raise RuntimeError(f"Trace {self.name}/{name} does not match its slots")
            self.columns[name].append(values)
        for lane, count in zip(*np.unique(converted["slot"], return_counts=True)):
            self.slot_rows[int(lane)] += int(count)
        self.pending += len(slot)
        self.rows += len(slot)
        self.pending_bytes += sum(values.nbytes for values in converted.values())
        if self.pending >= self.limit:
            self.flush()

    def flush(self):
        if self.pending:
            path = self.directory / f"{self.name}-{len(self.files):04d}.npz"
            require_archive_space(path.parent, self.pending_bytes)
            with measured_archive_write(path.parent, self.pending_bytes):
                np.savez(path, **{name: np.concatenate(rows) for name, rows in self.columns.items()})
            self.files.append(path)
            self.columns.clear()
            self.pending = 0
            self.pending_bytes = 0

    def slot(self, slot):
        self.flush()
        selected = defaultdict(list)
        for path in self.files:
            with np.load(path, allow_pickle=False) as arrays:
                mask = arrays["slot"] == slot
                if mask.any():
                    for name in arrays.files:
                        if name != "slot":
                            selected[name].append(arrays[name][mask])
        return {name: np.concatenate(rows) for name, rows in selected.items()}


class VectorStairTrace:
    """Persist only new course milestones, with terminal data on a separate stream."""

    def __init__(self, output, *, run_id, seed, policy_mode, retain_milestones=True):
        if policy_mode not in {"ppo_sample", "student_mean", "teacher_mean", "challenger_mean",
                               "recovery_candidate_mean", "mixed_robustness", "scripted_diagnostic"}:
            raise ValueError("Unknown stair trace behavior provenance")
        self.output, self.run_id = Path(output), str(run_id)
        self.seed, self.policy_mode = int(seed), policy_mode
        self.retain_milestones = retain_milestones and policy_mode in {"ppo_sample", "student_mean", "teacher_mean"}
        self.directory = None
        self.committed = []
        self.archive = None

    def __enter__(self):
        if self.directory is not None:
            raise RuntimeError("Stair trace session already opened")
        self.output.mkdir(parents=True, exist_ok=True)
        self.directory = Path(mkdtemp(prefix=".recording-", dir=self.output))
        self.actions = _Journal(self.directory, "actions", 256)
        self.physics = _Journal(self.directory, "physics", 2048)
        self.frames = _Journal(self.directory, "depth", 128)
        self.contact_points = _Journal(self.directory, "contact", 2048)
        self.rejected_states = _Journal(self.directory, "rejected", 20)
        self.committed = []
        self.archive = None
        self.env = None
        self.archive_in_progress = False
        return self

    def __exit__(self, _exc_type, exception, _traceback):
        space_error = exception if getattr(exception, "errno", None) == ENOSPC else None
        try:
            if (exception is not None and self.env is not None
                    and self.archive is None and not self.archive_in_progress and space_error is None):
                self._archive_exception(exception)
        except OSError as archive_error:
            if archive_error.errno == ENOSPC:
                space_error = archive_error
            raise
        finally:
            if space_error is not None:
                retained = self.output / f"unsealed-{self.directory.name.removeprefix('.recording-')}"
                try:
                    self.directory.rename(retained)
                except OSError:
                    retained = self.directory
                note_archive_failure(self.output, retained, space_error)
                print(f"Stair trace disk exhausted; preserved unsealed capture chunks at {retained}",
                      file=sys.stderr, flush=True)
            else:
                rmtree(self.directory)
            self.directory = None

    def start(self, env, net, log_std=None, *, heading_penalty=False):
        expect_log_std = self.policy_mode in {"ppo_sample", "mixed_robustness"}
        if (log_std is not None) != expect_log_std:
            raise ValueError("PPO trace provenance requires the behavior log standard deviation")
        self.behavior_sha = _policy_sha(net, log_std)
        checkpoint = getattr(self, "checkpoint_path", None)
        self.verified_checkpoint_path = None
        if checkpoint is not None:
            checkpoint = Path(checkpoint).resolve(strict=True)
            if _sha(checkpoint) != getattr(self, "checkpoint_sha256", None):
                raise ValueError("Stair trace pin does not match the passed behavior checkpoint digest")
            self.verified_checkpoint_path = str(checkpoint)
        self.log_std = None if log_std is None else _numpy(log_std)
        self.initial = {name: _numpy(value) for name, value in env.state.items()}
        self.heading_penalty = heading_penalty
        from simulation.isaaclab.stair_stable_reward import TERMS
        weights = TERMS if getattr(env.courses[0], "stable_support", False) else tuple(WEIGHTS)
        self.reward_names = weights + (HEADING_TERMS if heading_penalty else ())
        from simulation.isaaclab.stair_contact_curriculum import ContactResponse, FirstAscentLipAction
        if any(isinstance(getattr(t, "training_contact", None), ContactResponse) for t in getattr(env, "trackers", ())):
            self.reward_names += ("contact_response_s",)
        if any(isinstance(getattr(t, "training_contact", None), FirstAscentLipAction) for t in getattr(env, "trackers", ())):
            self.reward_names += (FirstAscentLipAction.charge_term,)
        if getattr(env, "dense_signal", None) is not None:
            self.reward_names += env.dense_signal.terms
        self.courses = tuple(env.courses)
        self.surface_names = tuple(sorted({surface for course in self.courses for surface in course.surface_names}))
        self.nonfoot_links = tuple(name for name in env.terrain_sensor_links if name not in env.excluded_foot_links)
        self.sensor_inventory, self.foot_assembly = env.terrain_collision_inventory, tuple(env.excluded_foot_links)
        self.surface_index = {name: i for i, name in enumerate(self.surface_names)}
        self.nonfoot_index = {name: i for i, name in enumerate(self.nonfoot_links)}
        self.rejected = {}
        self.pending = None
        self.pending_targets = None
        self.env = env

    def depth(self, env, policy, camera_meta, axial=None):
        slots = np.flatnonzero(env.active)
        frame_id, tick, processed = policy.latest
        source = {} if axial is None else dict(depth_raw_axial_m=axial[slots])
        source.update({name: camera_meta[name][slots] for name in ("left_axial_m", "right_axial_m") if name in camera_meta})
        self.frames.append(
            slots, depth_frame_id=np.full(len(slots), frame_id, dtype=np.int64),
            depth_exposure_tick=np.full(len(slots), tick, dtype=np.int64), depth_processed=processed[slots],
            depth_render_frame_ids=camera_meta["render_frame_ids"][slots], depth_valid_pixels=camera_meta["valid_pixels"][slots],
            **source,
        )

    def course_metadata(self, slot):
        meta = self.courses[slot].metadata()
        if self.heading_penalty:
            meta["heading_reward"] = heading_spec(self.heading_penalty)
        source = getattr(self.env, "command_source", None)
        if source is not None:
            meta.update(command_protocol=source.spec["mode"], command_experiment=source.spec,
                        speed_targets_m_s=source.schedule.targets[slot].tolist())
        return meta

    def prepare_action(self, slots, policy, *, body, depth, raw, mean, log_prob, start_tick, command, signals=None):
        if self.pending is not None:
            raise RuntimeError("Previous stair inference is still open")
        observed = _numpy(depth[slots])
        digests = np.asarray([list(sha256(image.tobytes(order="C")).digest()) for image in observed], dtype=np.uint8)
        def episode_frames(entries):
            frames = np.asarray(entries)
            return np.broadcast_to(frames, (len(slots), 8)) if frames.ndim == 1 else frames[:,slots].T

        columns = dict(
            episode_tick=np.full(len(slots), start_tick, dtype=np.int64),
            body_history=body[slots], depth_history_sha256=digests, raw_action=raw[slots],
            behavior_mean=mean[slots], command=command[slots],
            depth_history_frame_ids=episode_frames(policy.depth_frame_ids),
            depth_history_frame_ticks=episode_frames(policy.depth_frame_ticks),
        )
        source = getattr(self.env, "command_source", None)
        if source is not None:
            columns["requested_command"] = source.nominal[slots]
            if source.gate is not None:
                feet = [source.gate.last[i].get("swing_foot") for i in slots]
                columns["entry_swing_foot"] = np.asarray([-1 if foot is None else foot for foot in feet], dtype=np.int8)
                columns["entry_stable_support_proxy"] = np.asarray([source.gate.last[i]["stable_support_proxy"] for i in slots], dtype=bool)
                for key in ("phase", "reason"):
                    columns["entry_" + key] = np.asarray([source.gate.last[i][key] for i in slots], dtype="S64")
                if source.spec["mode"] == OBSERVED_SWING_EVAL:
                    for key in ("previous_swing_foot", "observed_liftoff_foot"):
                        sides = [source.gate.last[i][key] for i in slots]
                        columns["entry_" + key] = np.asarray([-1 if side is None else side for side in sides], dtype=np.int8)
                numeric_fields = ("edge_m", "center_offset_m", "yaw_error_rad", "rise_m", "toe_clearance_m", "heel_clearance_m")
                if source.spec["mode"] in ("random-speed-entry-v2", "random-speed-entry-v3", *WAYPOINT_MODES, OPERATOR_ONLY_EVAL, ASCENT_SWEEP_EVAL, PLANTED_RESTART_EVAL, OBSERVED_SWING_EVAL):
                    numeric_fields += ("first_tread_front_m", "first_tread_back_m", "first_tread_target_z_m", "target_last_optical_tick")
                if source.spec["mode"] == OPERATOR_ONLY_EVAL:
                    op = source.operator
                    columns["entry_gate_command"] = source.pre_operator[slots].copy()
                    columns["operator_reason"] = np.asarray([op.reason[i] for i in slots], dtype="S64")
                    columns["entry_foot_odometry_m"] = np.asarray([op.odometry[i].distance for i in slots])
                    columns["entry_waypoint_origin_m"] = op.origin[slots].copy()
                    columns["entry_waypoint_index"] = op.waypoint[slots].copy()
                if source.spec["mode"] in WAYPOINT_MODES:
                    columns["entry_foot_odometry_m"] = np.asarray([source.gate.odometry[i].distance for i in slots])
                    columns["entry_waypoint_origin_m"] = source.gate.origin[slots].copy()
                    columns["entry_waypoint_index"] = source.gate.waypoint[slots].copy()
                    columns["entry_retreats"] = source.gate.retry_count[slots].copy()
                for key in numeric_fields:
                    columns["entry_" + key] = np.asarray([source.gate.last[i].get(key) for i in slots], dtype=np.float32)
        if log_prob is not None:
            values = _numpy(log_prob[slots])
            columns.update(old_log_prob=values, log_prob_valid=np.isfinite(values))
        if signals is not None:
            columns.update({f"observed_{name}": value[slots] for name, value in signals.items() if name != "command"})
        self.pending = (_numpy(slots), {name: _numpy(value) for name, value in columns.items()})

    def targets(self, targets):
        if self.pending is not None:
            slots, _ = self.pending
            self.pending_targets = {name: _numpy(targets[name][slots]) for name in TARGET_FIELDS}

    def action(self, slots, policy, *, body, depth, raw, mean, log_prob, start_tick, accepted, command, step):
        if self.pending is None:
            self.prepare_action(slots, policy, body=body, depth=depth, raw=raw, mean=mean, log_prob=log_prob,
                                start_tick=start_tick, command=command)
        self.targets(step)
        self._finish_action(accepted, step["reward_terms"], step["terminal"], completed=True)
        for slot in slots:
            detail = step["rejected_candidates"][slot]
            if detail is not None:
                self.reject(int(slot), detail)

    def reject(self, slot, detail):
        if slot in self.rejected:
            return
        self.rejected[slot] = json_value(detail)
        self.rejected_states.append(
            np.array([slot], dtype=np.int64), candidate_tick=np.array([detail["candidate_tick"]], dtype=np.int64),
            accepted_tick=np.array([detail["accepted_tick"]], dtype=np.int64),
            requested_torque=_numpy(detail["requested_torque"])[None],
            applied_torque=_numpy(detail["applied_torque"])[None],
            **{name: _numpy(value)[None] for name, value in detail["candidate"].items()},
        )

    def _finish_action(self, accepted, reward_terms, terminal, *, completed):
        slots, columns = self.pending
        targets_ready = self.pending_targets is not None
        targets = self.pending_targets if targets_ready else {
            name: np.full_like(columns["raw_action"], np.nan) for name in TARGET_FIELDS
        }
        rewards = [reward_terms[slot] for slot in slots]
        if any(set(terms).difference(self.reward_names) for terms in rewards):
            raise RuntimeError("Encountered an unknown measured reward term")
        self.actions.append(
            slots, **columns, **targets, accepted_tick=accepted[slots],
            reward_terms=np.asarray([[terms.get(name, 0.) for name in self.reward_names] for terms in rewards], dtype=np.float64),
            reward_term_present=np.asarray([[name in terms for name in self.reward_names] for terms in rewards], dtype=bool),
            terminal_cause=np.asarray([terminal[slot] or "" for slot in slots], dtype="U64"),
            interval_complete=np.full(len(slots), completed, dtype=bool),
            targets_valid=np.full(len(slots), targets_ready, dtype=bool),
        )
        self.pending = None
        self.pending_targets = None

    def substep(self, env, admitted, action_tick, requested, applied, contacts, nonfoot_by_link, headings, point_contacts=None):
        slots = np.flatnonzero(admitted)
        if not len(slots):
            return
        forces = np.zeros((len(slots), 2, len(self.surface_names), 3), dtype=np.float64)
        body_load = np.zeros((len(slots), len(self.nonfoot_links)), dtype=np.float64)
        forbidden_force = np.zeros(len(slots), dtype=np.float64)
        route_exit = np.zeros(len(slots), dtype=bool)
        asc, desc, upper_supported, upper_crossed = [], [], [], []
        for row, slot in enumerate(slots):
            track = env.trackers[slot]
            if track.forbidden_contact is not None:
                forbidden_force[row] = track.forbidden_contact["normal_n"]
            route_exit[row] = track.route_exit_observed
            asc.append(track.up.levels if track.up is not None else 0)
            desc.append(track.down.levels if track.down is not None else 0)
            upper_supported.append(track.upper_support_s is not None and asc[-1] == track.course.steps)
            upper_crossed.append(track.crossing_s is not None)
            for contact in contacts[slot]:
                values = forces[row, contact.foot, self.surface_index[contact.surface]]
                values[0] += contact.normal_n
                if contact.is_top:
                    values[1] += contact.normal_n
                    values[2] += contact.normal_n * contact.slip_m_s
            for name, load in nonfoot_by_link[slot].items():
                body_load[row, self.nonfoot_index[name]] = load
        state = {f"physics_{name}": env.state[name][slots] for name in
                 ("root", "q", "dq", "torque", "torso_pose", "torso_vel", "foot_pose", "foot_vel")}
        self.physics.append(
            slots, physics_accepted_tick=env.accepted_ticks[slots],
            physics_action_tick=np.full(len(slots), action_tick, dtype=np.int64),
            physics_engine_tick=np.full(len(slots), env.tick, dtype=np.int64),
            physics_requested_torque=requested[slots], physics_applied_torque=applied[slots],
            physics_foot_surface_load=forces, physics_nonfoot_upward_load_by_link=body_load,
            physics_forbidden_normal_n=forbidden_force, physics_route_exit=route_exit,
            physics_heading_forward_x=headings[slots], physics_ascent_levels=np.asarray(asc, dtype=np.int64),
            physics_descent_levels=np.asarray(desc, dtype=np.int64),
            physics_upper_supported=np.asarray(upper_supported, dtype=bool),
            physics_upper_crossed=np.asarray(upper_crossed, dtype=bool), **state,
        )
        if point_contacts:
            lengths = [len(rows) for _, _, _, rows in point_contacts]
            self.contact_points.append(
                np.repeat([lane for lane, _, _, _ in point_contacts], lengths),
                accepted_tick=np.repeat([env.accepted_ticks[lane] for lane, _, _, _ in point_contacts], lengths),
                sensor_id=np.repeat([body for _, body, _, _ in point_contacts], lengths),
                surface_id=np.repeat([self.surface_index[surface] for _, _, surface, _ in point_contacts], lengths),
                points=np.concatenate([rows for _, _, _, rows in point_contacts]),
            )

    def finish(self, reports):
        self._archive_rollout(reports, status="recorded")
        if not self.retain_milestones:
            return []
        best_path = self.output / "best.json"
        with (self.output / ".index.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            index = json.loads(best_path.read_text()) if best_path.exists() else dict(schema=1, conditions={})
            if index.get("schema") != 1:
                raise RuntimeError("Unsupported stair trace index schema")
            for report in reports:
                self._store_improvement(report, index["conditions"])
            if self.committed:
                temp = self.directory / "best.json"
                _save_json(temp, index)
                os.replace(temp, best_path)
        return list(self.committed)

    def _archive_rollout(self, reports, *, status, error=None):
        if self.archive is not None:
            return
        self.archive_in_progress = True
        journals = dict(action=self.actions, physics=self.physics, depth=self.frames,
                        contact=self.contact_points, rejected=self.rejected_states)
        if sorted(report["slot"] for report in reports) != list(range(len(self.courses))):
            raise RuntimeError("Full rollout archive requires one outcome for every started slot")
        provenance = getattr(self, "lane_provenance", {})
        final = {name: _numpy(value) for name, value in self.env.state.items()}
        lanes, clock_errors = [], []
        for report in reports:
            slot = report["slot"]
            rows = {name: table.slot_rows.get(slot, 0) for name, table in journals.items()}
            if status == "recorded" and (rows["physics"] != report["accepted_ticks"]
                                        or rows["action"] != report["policy_steps"] or not rows["depth"]):
                clock_errors.append(slot)
            lane = {name: value for name, value in report.items()
                    if name not in {"actions", "last_accepted_state", "rejected_candidate"}}
            lane.update(
                initial_state={name: value[slot] for name, value in self.initial.items()},
                last_accepted_state={name: value[slot] for name, value in final.items()},
                course_geometry=self.course_metadata(slot), stream_rows=rows,
                lane_world_y_m=float(self.env.lanes[slot]),
                behavior_provenance=provenance.get(slot, {}),
                rejected_candidate=self.rejected.get(slot, report.get("rejected_candidate")),
            )
            lanes.append(lane)
        if clock_errors:
            status = "incomplete"
            error = f"Incomplete measured clocks in lanes {clock_errors}"
        receipt = json_value(dict(
            schema=1, archive_kind="all_started_episodes", status=status, error=error, lanes=lanes,
            run_id=self.run_id, seed=self.seed, policy_mode=self.policy_mode, physics_dt_s=PHYSICS_DT,
            gait_rule_id=common_gait_rule(self.courses), behavior_policy_sha256=self.behavior_sha, behavior_log_std=self.log_std,
            checkpoint_sha256=getattr(self, "checkpoint_sha256", None), checkpoint_path=self.verified_checkpoint_path,
            verification_trials=getattr(self, "verification_trials", None), reset_metadata=getattr(self.env, "reset_metadata", None),
            terrain_collision_inventory=self.sensor_inventory, excluded_foot_links=self.foot_assembly,
            terrain_sensor_links=self.env.terrain_sensor_links, surface_names=self.surface_names,
            physics_joint_order=getattr(getattr(self.env, "robot", None), "joint_names", None),
            nonfoot_link_order=self.nonfoot_links, contact_point_features=CONTACT_FEATURES, reward_names=self.reward_names,
            foot_surface_load_features=("normal_n", "top_normal_n", "top_normal_times_slip_n_m_s"),
            depth_history_encoding="exact indexed processed exposures plus SHA-256 of actual actor depth input",
        ))
        self.archive = write_episode_archive(self.output, self.directory, journals, receipt)
        self.archive_in_progress = False
        if clock_errors:
            raise RuntimeError(f"{error}; captured raw evidence in {self.archive['receipt_path']}")

    def _archive_exception(self, exception):
        size = len(self.courses)
        if self.pending is not None:
            self._finish_action(self.env.accepted_ticks, [{} for _ in range(size)], self.env.terminations, completed=False)
        reports = []
        for slot, course in enumerate(self.courses):
            cause = self.env.terminations[slot]
            reports.append(dict(
                slot=slot, course=course.kind, rise_m=course.rise_m, going_m=course.going_m, outcome=cause or "collection_error",
                terminal_cause=cause, accepted_ticks=self.physics.slot_rows.get(slot, 0),
                environment_accepted_ticks=int(self.env.accepted_ticks[slot]),
                policy_steps=self.actions.slot_rows.get(slot, 0), support=self.env.trackers[slot].report(),
            ))
        self._archive_rollout(reports, status="interrupted", error=f"{type(exception).__name__}: {exception}")

    def _store_improvement(self, report, conditions):
        slot, course, rise = report["slot"], report["course"], report["rise_m"]
        complete = report["outcome"] == "complete"
        support = report["support"]
        levels = dict(ascent_levels=support["ascent_levels"], descent_levels=support["descent_levels"], complete=complete,
                      upper_supported=(support["upper_support_s"] is not None
                                       and support["ascent_levels"] == self.courses[slot].steps),
                      upper_crossed=support["upper_crossed_s"] is not None)
        key = f"{self.policy_mode}/{course}/{round(rise * 1000):03d}/{round(self.courses[slot].going_m * 1000):03d}"
        previous = conditions.get(key, dict(ascent_levels=0, descent_levels=0, complete=False))
        if not self._eligible(levels, previous):
            return

        actions, physics, frames = self.actions.slot(slot), self.physics.slot(slot), self.frames.slot(slot)
        if not actions or not physics or not frames:
            raise RuntimeError("An ordered support milestone is missing a measured time series")
        if "depth_history" not in actions:
            actions["depth_history"] = restore_depth_history(actions, frames)
        ticks = physics["physics_accepted_tick"]
        if not np.array_equal(ticks, np.arange(1, report["accepted_ticks"] + 1)):
            raise RuntimeError("Accepted physics trace is discontinuous")
        asc, desc = physics["physics_ascent_levels"], physics["physics_descent_levels"]
        upper_supported, upper_crossed = physics["physics_upper_supported"], physics["physics_upper_crossed"]
        support_gained = (np.diff(asc + desc, prepend=0) > 0) | np.diff(upper_supported, prepend=False)
        gained = np.flatnonzero(support_gained)
        if not len(gained) or (asc[-1], desc[-1]) != (levels["ascent_levels"], levels["descent_levels"]):
            raise RuntimeError("A reported course level has no matching measured support transition")
        milestone = np.flatnonzero(support_gained | np.diff(upper_crossed, prepend=False))
        events = [dict(tick=int(ticks[i]), ascent_levels=int(asc[i]), descent_levels=int(desc[i]),
                       upper_supported=bool(upper_supported[i]), upper_crossed=bool(upper_crossed[i]))
                  for i in milestone]
        end_tick = int(ticks[-1])
        if not complete:
            # Cut before the terminal action and the start of a sustained gait fault.
            safe_until = end_tick if report["outcome"] == "collector_cut" else int(actions["episode_tick"][-1])
            violation = support.get("gait_violation")
            if violation is not None:
                safe_until = min(safe_until, int(violation["accepted_tick"]) - SUPPORT_STEPS)
            usable = gained[ticks[gained] <= safe_until]
            if not len(usable):
                return
            last = int(usable[-1])
            end_tick = int(ticks[last])
            levels.update(ascent_levels=int(asc[last]), descent_levels=int(desc[last]),
                          upper_supported=bool(upper_supported[last]), upper_crossed=bool(upper_crossed[safe_until - 1]))
            if not self._eligible(levels, previous):
                return

        entry = self._write_episode(report, levels, events, end_tick, actions, physics, frames)
        if _order(levels) > _order(previous):
            conditions[key] = entry
        else:
            previous["corroboration"] = entry
        self.committed.append(entry)

    def _eligible(self, levels, previous):
        current_order, previous_order = _order(levels), _order(previous)
        return (current_order > previous_order or
                (current_order == previous_order and current_order[0] > 0
                 and previous.get("run_id") != self.run_id and "corroboration" not in previous))

    def _write_episode(self, report, levels, events, end_tick, actions, physics, frames):
        slot = report["slot"]
        ticks = physics["physics_accepted_tick"]
        prefix_action = actions["episode_tick"] < end_tick
        prefix_frames = frames["depth_exposure_tick"] <= end_tick
        prefix_physics = ticks <= end_tick
        retained = _slice(actions, physics, frames, prefix_action, prefix_physics, prefix_frames)
        retained["accepted_tick"] = np.minimum(retained["accepted_tick"], end_tick)
        if not levels["complete"]:
            for name in ("terminal_cause", "reward_terms", "reward_term_present", "interval_complete"):
                retained.pop(name, None)
        _verify_depth(retained)
        lane_dir = self.directory / f"lane-{slot:03d}"
        lane_dir.mkdir()
        prefix = dict(path="prefix.npz", sha256=_save_npz(lane_dir / "prefix.npz", retained),
                      rows=int(prefix_action.sum()), end_accepted_tick=end_tick)

        diagnostic = None
        if not levels["complete"]:
            suffix_action = (actions["episode_tick"] >= end_tick) | (actions["accepted_tick"] > end_tick)
            needed = np.unique(actions["depth_history_frame_ids"][suffix_action])
            suffix_frame = np.isin(frames["depth_frame_id"], needed) | ~prefix_frames
            suffix = _slice(actions, physics, frames, suffix_action, ~prefix_physics, suffix_frame)
            _verify_depth(suffix)
            diagnostic = dict(path="failure.npz", sha256=_save_npz(lane_dir / "failure.npz", suffix),
                              rows=int(suffix_action.sum()), end_accepted_tick=int(ticks[-1]),
                              rejected_candidate=self.rejected.get(slot))

        contact = physics["physics_foot_surface_load"][..., 0] > 0.
        starts = contact & ~np.concatenate((np.zeros_like(contact[:1]), contact[:-1]))
        touchdown = [dict(tick=int(ticks[i]), foot=int(foot), surface=self.surface_names[surface])
                     for i, foot, surface in np.argwhere(starts)]
        receipt = self._receipt(report, levels, events, touchdown, prefix, diagnostic)
        receipt_sha = _save_json(lane_dir / "receipt.json", receipt)
        episodes = self.output / "episodes"
        episodes.mkdir(exist_ok=True)
        destination = episodes / receipt_sha
        if not destination.exists():
            lane_dir.rename(destination)
        elif _sha(destination / "receipt.json") != receipt_sha:
            raise RuntimeError("Content-addressed stair trace receipt mismatch")
        return dict(receipt_path=str((destination / "receipt.json").relative_to(self.output)),
                    receipt_sha256=receipt_sha, run_id=self.run_id, **levels)

    def _receipt(self, report, levels, events, touchdown, prefix, diagnostic):
        slot = report["slot"]
        return dict(
            schema=1, gait_rule_id=self.courses[slot].gait_rule_id, run_id=self.run_id, seed=self.seed, policy_mode=self.policy_mode,
            behavior_policy_sha256=self.behavior_sha, behavior_log_std=self.log_std,
            checkpoint_sha256=getattr(self, "checkpoint_sha256", None),
            slot=slot, course=report["course"], rise_m=report["rise_m"], going_m=self.courses[slot].going_m,
            lane_world_y_m=float(self.env.lanes[slot]), course_geometry=self.course_metadata(slot),
            initial_state={name: value[slot] for name, value in self.initial.items()},
            accepted_ticks=report["accepted_ticks"], outcome=report["outcome"], physics_dt_s=PHYSICS_DT,
            support=report["support"], ordered_support_events=events, foot_touchdowns=touchdown,
            positive_prefix=prefix, failure_diagnostics=diagnostic,
            terrain_collision_inventory=self.sensor_inventory, excluded_foot_links=self.foot_assembly,
            surface_names=self.surface_names, nonfoot_link_order=self.nonfoot_links,
            **({"reward_names": self.reward_names} if self.reward_names != tuple(WEIGHTS) else {}),
            foot_surface_load_features=("normal_n", "top_normal_n", "top_normal_times_slip_n_m_s"),
            **levels,
        )


def _order(levels):
    return (levels["ascent_levels"] + levels["descent_levels"], levels["complete"],
            levels.get("upper_crossed", False), levels.get("upper_supported", False))


def _verify_depth(columns):
    ids = columns["depth_history_frame_ids"]
    if not ids.size:
        return
    referenced = np.searchsorted(columns["depth_frame_id"], ids)
    if (np.any(referenced >= len(columns["depth_frame_id"]))
            or not np.array_equal(columns["depth_frame_id"][referenced], ids)
            or not np.array_equal(columns["depth_exposure_tick"][referenced], columns["depth_history_frame_ticks"])
            or not np.array_equal(columns["depth_processed"][referenced], columns["depth_history"])):
        raise RuntimeError("Recorded network depth histories differ from actual exposure records")


def _slice(actions, physics, frames, action_mask, physics_mask, frame_mask):
    return {
        name: values[mask]
        for stream, mask in ((actions, action_mask), (physics, physics_mask), (frames, frame_mask))
        for name, values in stream.items()
    }


def verify_saved_trace(receipt_path):
    """Reload one sealed trace and verify its hashes, clocks, and action contract."""
    path = Path(receipt_path)
    if path.parent.name != _sha(path):
        raise ValueError("Stair receipt hash differs from its content address")
    receipt = json.loads(path.read_text())
    first_tick, actor_rows = 1, 0
    embedded_mean = True
    prefix = receipt["positive_prefix"]
    for record in (prefix, receipt["failure_diagnostics"]):
        if record is None:
            continue
        dataset = path.with_name(record["path"])
        if _sha(dataset) != record["sha256"]:
            raise ValueError("Stair trace NPZ checksum mismatch")
        with np.load(dataset, allow_pickle=False) as data:
            rows, end_tick = record["rows"], record["end_accepted_tick"]
            embedded_mean &= _verify_saved_columns(data, receipt, first_tick, end_tick, rows, record is prefix)
            first_tick, actor_rows = end_tick + 1, actor_rows + rows
    if first_tick - 1 != receipt["accepted_ticks"]:
        raise ValueError("Stair trace does not cover the final accepted state")
    rejected = (receipt["failure_diagnostics"] or {}).get("rejected_candidate")
    if rejected is not None and (rejected["accepted_tick"] != receipt["accepted_ticks"]
                                or rejected["candidate_tick"] != receipt["accepted_ticks"] + 1):
        raise ValueError("Rejected candidate does not immediately follow the final accepted state")
    return dict(run_id=receipt["run_id"], slot=receipt["slot"], physics_rows=first_tick - 1, actor_rows=actor_rows,
                embedded_behavior_mean=embedded_mean,
                ppo_log_prob_recomputed=embedded_mean and receipt["policy_mode"] == "ppo_sample")


def _verify_saved_columns(data, receipt, first_tick, end_tick, rows, prefix):
    clock = data["physics_accepted_tick"]
    if not np.array_equal(clock, np.arange(first_tick, end_tick + 1)):
        raise ValueError("Stair trace's accepted physics clock is discontinuous")
    action_tick, accepted = data["episode_tick"], data["accepted_tick"]
    if (len(action_tick) != rows or np.any(accepted > end_tick)
            or np.any(np.diff(action_tick) != POLICY_STEPS) or np.any(action_tick > accepted)
            or np.any(data["depth_history_frame_ticks"] > action_tick[:, None])
            or np.any(~np.isin(data["physics_action_tick"], action_tick))
            or not np.array_equal(data["physics_engine_tick"], clock)
            or not np.array_equal(data["depth_exposure_tick"],
                                  (data["depth_frame_id"] * PHYSICS_HZ + DEPTH_HZ - 1) // DEPTH_HZ)):
        raise ValueError("Stair trace policy, accepted step, and depth clocks disagree")
    if prefix and (not len(clock) or np.any(action_tick >= end_tick)):
        raise ValueError("Stair positive step clock crosses its support boundary")
    _verify_depth(data)
    sampled = receipt["policy_mode"] == "ppo_sample"
    embedded_mean = "behavior_mean" in data
    if sampled:
        if ("old_log_prob" not in data or not np.isfinite(data["old_log_prob"]).all()
                or np.asarray(receipt["behavior_log_std"]).shape != (29,)):
            raise ValueError("PPO trace is missing its sampled log probabilities or behavior standard deviation")
        if not embedded_mean:
            return False  # Earlier receipts need the checkpoint to recompute the mean.
        log_std = np.asarray(receipt["behavior_log_std"], dtype=np.float64)
        centered = (data["raw_action"].astype(np.float64) - data["behavior_mean"]) * np.exp(-log_std)
        calculated = (-.5 * centered**2 - log_std - .5 * np.log(2 * np.pi)).sum(axis=1)
        if not np.allclose(data["old_log_prob"], calculated, rtol=1e-4, atol=2e-4):
            raise ValueError("Saved PPO action likelihood differs from its measured behavior mean")
    elif ("old_log_prob" in data
          or (embedded_mean and not np.array_equal(data["raw_action"], data["behavior_mean"]))):
        raise ValueError("Actor trace action mode does not match its measured output")
    return embedded_mean
