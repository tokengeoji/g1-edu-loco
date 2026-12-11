# Author: Codex (IIC)
"""Fit occasional cloned students on recent, teacher-labelled stair observations."""

from collections import deque
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from simulation.isaaclab.stair_demonstrations import load_demonstrations
from simulation.policy.prepare import FILES

PHASES = ("standing", "approach", "near_terminal", "tread", "destination_stop")
BODY_SHAPE = (768,)
DEPTH_SHAPE = (8, 18, 32)
ACTION_SHAPE = (29,)
WINDOW = 4
MAX_ROWS_PER_ROLLOUT = 512
MAX_VECTOR_DEMONSTRATIONS = 2048
FIT_STEPS = 32
FIT_LR = 1e-4
SEED = 91273
NONFOOT_FORCE_N = 34.445
NONFOOT_STEPS = 20
LEGACY_BODY_CONTACT = "UNKNOWN_NO_NONFOOT_TELEMETRY"
MEASURED_GAIT_RULE = "foot-support-forward-v1"


def recovery_ancestors(manifest):
    """Verify a migration chain while preserving the original historical inputs."""
    mutable_fields = {"parent_recovery_manifest", "historical_body_contact_filter", "measured_vector_teacher_manifest"}
    references = []
    seen = set()
    while "parent_recovery_manifest" in manifest:
        reference = manifest["parent_recovery_manifest"]
        path = Path(reference["path"]).resolve(strict=True)
        if path in seen:
            raise ValueError("Recovery manifest ancestry contains a cycle")
        seen.add(path)
        contents = path.read_bytes()
        parent = json.loads(contents)
        if (sha256(contents).hexdigest() != reference["sha256"]
                or {key: value for key, value in manifest.items() if key not in mutable_fields}
                != {key: value for key, value in parent.items() if key not in mutable_fields}):
            raise ValueError("Body-contact migration must preserve its pinned recovery parent")
        references.append(reference["sha256"])
        manifest = parent
    return manifest, references


def read_demo_manifest(path):
    contents = path.read_bytes()
    manifest = json.loads(contents)
    historical_manifest, ancestor_digests = recovery_ancestors(manifest)
    contact_filter = manifest.get("historical_body_contact_filter")
    measured_vector = manifest.get("measured_vector_teacher_manifest")
    if bool(ancestor_digests) != (contact_filter is not None) or (measured_vector and contact_filter is None):
        raise ValueError("Body-contact migration needs a pinned recovery parent and filtering receipt")
    sources = manifest["demonstrations"]
    if manifest["teacher_onnx_sha256"] != FILES:
        raise ValueError("Recovery manifest does not refer to the verified public policy")
    isaac = [entry["source_path"] for entry in sources if entry["source_engine"] == "isaac"]
    mujoco = [entry["source_path"] for entry in sources if entry["source_engine"] == "mujoco"]
    actual = {item.episode_id: item for item in load_demonstrations(isaac, mujoco)}
    for expected in sources:
        episode = actual[expected["episode_id"]]
        if (not expected["reported_success"] or not expected["full_trajectory"]
                or episode.provenance != expected):
            raise ValueError(f"Demonstration does not match its validated receipt: {episode.episode_id}")
    if contact_filter is not None:
        verified = historical_body_contact_filter(sources)
        if contact_filter != verified:
            raise ValueError("Body-contact filtering receipt differs from the verified archived physics")
        excluded = set(verified["excluded_episodes"])
    else:
        excluded = set()
    eligible = [source for source in sources if source["episode_id"] not in excluded
                and (measured_vector is None or source["source_engine"] == "mujoco")]
    episodes = [actual[entry["episode_id"]] for entry in eligible]
    if not episodes:
        raise ValueError("No eligible historical demonstration episodes remain")
    data = tuple(torch.from_numpy(np.concatenate([getattr(ep, key) for ep in episodes]))
                 for key in ("body_history", "depth_history", "raw_action"))
    receipt = dict(path=str(path.resolve()), sha256=sha256(contents).hexdigest(),
                   episodes=eligible, historical_rows=len(data[0]))
    if contact_filter is not None:
        receipt.update(parent_manifest_sha256=ancestor_digests[0], ancestor_manifest_sha256=ancestor_digests,
                       body_contact_filter=contact_filter)
    if "vector_teacher_manifest" in manifest:
        base = manifest["base_dagger_manifest"]
        base_path = Path(base["path"])
        base_contents = base_path.read_bytes()
        supplemental = {"vector_teacher_manifest", "base_dagger_manifest"}
        if (sha256(base_contents).hexdigest() != base["sha256"]
                or {key: value for key, value in historical_manifest.items()
                    if key not in supplemental} != json.loads(base_contents)):
            raise ValueError("Supplemental demonstrations must preserve the verified historical manifest")
        receipt["base_manifest_sha256"] = base["sha256"]
        vector_data, vector_receipt = read_vector_demonstrations(
            measured_vector if measured_vector is not None else manifest["vector_teacher_manifest"],
            require_body_contact=measured_vector is not None,
        )
        if measured_vector is not None:
            receipt["retired_legacy_isaac_rows"] = sum(source["safe_rows"] for source in sources
                                                       if source["source_engine"] == "isaac")
        elif contact_filter is not None:
            vector_receipt["body_contact_status"] = contact_filter["legacy_vector_status"]
        receipt["vector_teacher"] = vector_receipt
        data = tuple(torch.cat((historical, vector)) for historical, vector in zip(data, vector_data))
    receipt["rows"] = len(data[0])
    return data, receipt


def column(batch, key, size):
    array = torch.as_tensor(batch[key]).detach().cpu().numpy()
    if array.shape != (size,):
        raise ValueError(f"Unexpected size for recovery column {key}: {array.shape}")
    return array


def rollout_phase(batch, size):
    slot = column(batch, "slot", size)
    exact_tick = "episode_tick" in batch
    ticks = column(batch, "episode_tick" if exact_tick else "accepted_tick", size)
    terminal = column(batch, "terminal", size).astype(bool)
    moving = torch.as_tensor(batch["command"]).detach().cpu().numpy()[:, 0] > 0
    phase = moving.astype(np.int64)
    for lane in np.unique(slot):
        lane_rows = np.flatnonzero(slot == lane)
        difference = np.diff(ticks[lane_rows])
        if np.any(difference < 0) or (exact_tick and np.any(difference == 0)):
            raise ValueError(f"Recovery source is not chronologically ordered in lane {lane}")
        final = lane_rows[-1]
        if terminal[final]:
            recent = lane_rows[(ticks[lane_rows] >= ticks[final] - 150) & moving[lane_rows]]
            phase[recent] = 2
    if "support_levels" in batch:
        levels = column(batch, "support_levels", size)
        next_levels = column(batch, "next_support_levels", size) if "next_support_levels" in batch else levels
        if np.any(levels < 0) or np.any(next_levels < levels):
            raise ValueError("Invalid qualified support counters in recovery source")
        phase[(levels > 0) | (next_levels > levels)] = 3
        phase[(levels > 0) & ~moving] = 4
    return phase, slot, ticks


def sample_rows(phase, seed, limit=MAX_ROWS_PER_ROLLOUT):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(phase == i) for i in np.unique(phase)]
    cap = limit // len(groups)
    samples = [rng.choice(group, size=min(cap, len(group)), replace=False) for group in groups]
    selected = np.concatenate(samples)
    remaining = np.setdiff1d(np.arange(len(phase)), selected, assume_unique=True)
    spare = min(limit - len(selected), len(remaining))
    return np.sort(np.concatenate((selected, rng.choice(remaining, size=spare, replace=False))))


def cpu_tensor(batch, name, selected, shape):
    tensor = torch.as_tensor(batch[name]).detach()
    if tensor.ndim != len(shape) + 1 or tensor.shape[1:] != shape:
        raise ValueError(f"Invalid {name} shape for student-state relabelling")
    index = torch.as_tensor(selected, device=tensor.device)
    result = tensor[index].to(device="cpu", dtype=torch.float32).contiguous()
    if not torch.isfinite(result).all():
        raise ValueError(f"Nonfinite {name} in student rollout")
    return result


def row_receipt(rows):
    digest = sha256()
    for key in ("body", "depth", "label", "phase", "row_ids", "slot", "tick"):
        tensor = rows[key]
        digest.update(key.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def file_receipt(path):
    path = Path(path)
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return dict(path=str(path.resolve()), sha256=digest.hexdigest())


def mujoco_body_contact_receipt(source):
    """Independently count consecutive loaded non-foot/terrain contact intervals."""
    path = Path(source["source_path"])
    physics = file_receipt(path / "physics_steps.npz")
    terrain = file_receipt(path / "terrain.json")
    if (source["hashes"]["physics_sha256"] != physics["sha256"]
            or source["hashes"]["terrain_sha256"] != terrain["sha256"]):
        raise ValueError("Archived contact sources changed after the demonstration was validated")
    world_ids = [item["id"] for item in json.loads(Path(terrain["path"]).read_text())["world_geoms"]]
    with np.load(physics["path"], allow_pickle=False) as archive:
        pairs = archive["contact_geom"]
        names = archive["geom_names"]
        steps = archive["contact_step"]
        positive_normal = archive["contact_wrench_local"][:, 0]
        accepted = archive["accepted"]
        pre, post = archive["time_pre_s"], archive["time_post_s"]
        foot = archive["contact_foot"]
    if (pairs.shape != (len(steps), 2) or np.any((pairs < 0) | (pairs >= len(names)))
            or np.any((steps < 0) | (steps >= len(accepted)))
            or not np.isfinite(positive_normal).all()
            or not np.allclose(post - pre, .002, rtol=0, atol=1e-8)):
        raise ValueError("Malformed archived contact data")
    world = np.isin(pairs, world_ids)
    nonfoot = (world.sum(axis=1) == 1) & (foot < 0) & accepted[steps] & (positive_normal > 0.)
    robot_geom = np.where(world[:, 0], pairs[:, 1], pairs[:, 0])
    world_geom = np.where(world[:, 0], pairs[:, 0], pairs[:, 1])
    windows = []
    for robot, surface in np.unique(np.stack((robot_geom[nonfoot], world_geom[nonfoot]), axis=1), axis=0):
        selected = nonfoot & (robot_geom == robot) & (world_geom == surface)
        force = np.bincount(steps[selected], weights=positive_normal[selected], minlength=len(accepted))
        loaded = np.flatnonzero(force >= NONFOOT_FORCE_N)
        for interval in np.split(loaded, np.flatnonzero(np.diff(loaded) > 1) + 1):
            if len(interval) >= NONFOOT_STEPS:
                windows.append(dict(robot_geom_id=int(robot), terrain_geom=str(names[surface]),
                                    first_s=round(float(pre[interval[0]]), 6),
                                    last_s=round(float(post[interval[-1]]), 6),
                                    accepted_steps=len(interval), peak_normal_n=round(float(force[interval].max()), 6)))
    status = ("MEASURED_SUSTAINED_NONFOOT" if windows else "NO_SUSTAINED_NONFOOT_IN_ARCHIVE")
    return dict(status=status, physics=physics, terrain=terrain, positive_nonfoot_points=int(nonfoot.sum()),
                sustained_windows=sorted(windows, key=lambda interval: interval["first_s"]))


def historical_body_contact_filter(sources):
    episodes = {}
    excluded = []
    discarded_rows = 0
    for source in sources:
        episode_id = source["episode_id"]
        if source["source_engine"] == "mujoco":
            receipt = mujoco_body_contact_receipt(source)
        else:
            receipt = dict(status=LEGACY_BODY_CONTACT)
        episodes[episode_id] = receipt
        if receipt["status"] == "MEASURED_SUSTAINED_NONFOOT":
            excluded.append(episode_id)
            discarded_rows += source["safe_rows"]
    return dict(normal_force_threshold_n=NONFOOT_FORCE_N, consecutive_accepted_steps=NONFOOT_STEPS,
                physics_dt_s=.002, legacy_vector_status=LEGACY_BODY_CONTACT, episodes=episodes,
                excluded_episodes=excluded, excluded_historical_rows=discarded_rows)


def gait_terminal_tick(lane, duration_s):
    support = lane["support"]
    # The first measured vector capture recorded every lane's guard counters
    # and the relative rule, but did not serialize the newton threshold.
    threshold = support.get("support_threshold_n")
    nonfoot_load = support["nonfoot_peak_upward_load_n"]
    violations = {"nonfoot_support": support["nonfoot_max_sustained_s"],
                  "backward_facing": support["backward_max_progressing_s"]}
    if (lane["gait_rule_id"] != MEASURED_GAIT_RULE or support["gait_rule_id"] != MEASURED_GAIT_RULE
            or support["gait_checked_ticks"] != lane["accepted_ticks"]
            or not np.isfinite([nonfoot_load, *violations.values()]).all() or nonfoot_load < 0
            or any(value < 0 or value > duration_s + 1e-9 for value in violations.values())
            or (threshold is not None and (
                not np.isfinite(threshold) or threshold <= 0
                or (violations["nonfoot_support"] > 0.) != (nonfoot_load >= threshold)
            ))):
        raise ValueError(f"Invalid measured gait receipt for vector teacher lane {lane['slot']}")
    recorded = support["gait_violation"]
    triggered = {cause for cause, elapsed in violations.items() if elapsed + 1e-9 >= duration_s}
    if recorded is None and not triggered:
        return None
    if (recorded is None or lane["success"] or recorded["cause"] not in triggered
            or recorded["accepted_tick"] != lane["accepted_ticks"]
            or abs(recorded["time_s"] - recorded["accepted_tick"] / 500) > 1e-9):
        raise ValueError(f"Invalid gait terminal for vector teacher lane {lane['slot']}")
    if recorded["cause"] == "nonfoot_support":
        load = recorded["nonfoot_upward_load_n"]
        if not np.isfinite(load) or load <= 0 or (threshold is not None and load < threshold):
            raise ValueError(f"Unloaded non-foot terminal in vector teacher lane {lane['slot']}")
    if recorded["cause"] == "backward_facing" and (
        recorded["heading_forward_x"] >= 0 or recorded["forward_velocity_m_s"] <= 0
    ):
        raise ValueError(f"Backward terminal lacks opposite facing and forward travel in lane {lane['slot']}")
    return recorded["accepted_tick"]


def read_vector_demonstrations(spec, *, require_body_contact=False):
    """Read a sealed teacher-only dataset with independent lane/window checks."""
    manifest_ref = file_receipt(spec["path"])
    summary_ref = file_receipt(spec["summary"]["path"])
    if manifest_ref["sha256"] != spec["sha256"] or summary_ref["sha256"] != spec["summary"]["sha256"]:
        raise ValueError("Vector teacher receipts differ from the supplemental manifest")
    manifest = json.loads(Path(manifest_ref["path"]).read_text())
    summary = json.loads(Path(summary_ref["path"]).read_text())
    if (manifest["policy"] != "verified_fixed_public_mean" or manifest["model_sha256"] != FILES
            or summary["status"] != "TEACHER_DEMONSTRATIONS_COLLECTED"
            or manifest["run_id"] != summary["run_id"] or summary["manifest_sha256"] != spec["sha256"]
            or any(report[key] != 0 for report in (manifest, summary)
                   for key in ("optimizer_steps", "student_episodes"))
            or any(report["data_role"] != "imitation_demonstrations_only" for report in (manifest, summary))):
        raise ValueError("Vector teacher manifest does not describe fixed policy demonstrations")
    dataset = summary["dataset"]
    data_ref = file_receipt(dataset["path"])
    if data_ref["sha256"] != dataset["sha256"] or dataset["rows"] <= 0:
        raise ValueError("Vector teacher archive is missing retained demonstrations or has a different SHA")
    with np.load(data_ref["path"], allow_pickle=False) as archive:
        arrays = [archive[key] for key in ("body_history", "depth_history", "raw_action")]
        slot, start, accepted, levels, next_levels, complete = (
            archive[key] for key in ("slot", "episode_tick", "accepted_tick", "support_levels",
                                     "next_support_levels", "lane_complete")
        )
    count = dataset["rows"]
    if (any(arr.shape != (count, *shape) or arr.dtype != np.float32 or not np.isfinite(arr).all()
            for arr, shape in zip(arrays, (BODY_SHAPE, DEPTH_SHAPE, ACTION_SHAPE)))
            or any(arr.shape != (count,) or not np.issubdtype(arr.dtype, np.integer)
                   for arr in (slot, start, accepted, levels, next_levels))
            or complete.shape != (count,) or complete.dtype != np.bool_
            or np.any((arrays[1] < 0.) | (arrays[1] > 1.))
            or np.any((start < 0) | (levels < 0) | (next_levels < levels))
            or np.count_nonzero(complete) != dataset["complete_rows"]
            or count - np.count_nonzero(complete) != dataset["partial_rows"]):
        raise ValueError("Invalid vector teacher tensors")

    reports = {lane["slot"]: lane for lane in summary["lanes"]}
    if len(reports) != manifest["physical_envs"] or set(np.unique(slot)) - reports.keys():
        raise ValueError("Invalid vector teacher lane IDs")
    padding = round(manifest["partial_support_window_padding_s"] * 500)
    tail = round(manifest["unsafe_tail_s"] * 500)
    gait_ends = {}
    if require_body_contact:
        criteria = manifest["episode_criteria"]
        if (criteria["gait_rule_id"] != MEASURED_GAIT_RULE
                or summary["metadata"]["gait_rule_id"] != MEASURED_GAIT_RULE
                or criteria["nonfoot_support_min_bodyweight_fraction"] != .1
                or criteria["gait_violation_min_s"] != .04
                or criteria["course_heading"] != [1., 0., 0.]
                or tail < 150):
            raise ValueError("Measured teacher data did not use the expected guarded gait criteria")
        gait_ends = {number: gait_terminal_tick(lane, criteria["gait_violation_min_s"])
                     for number, lane in reports.items()}
    for number, lane in reports.items():
        rows = np.flatnonzero(slot == number)
        if len(rows) != lane["demonstration"]["retained_rows"]:
            raise ValueError(f"Receipt count mismatch for vector teacher lane {number}")
        if not len(rows):
            continue
        duration = accepted[rows] - start[rows]
        if not np.all(complete[rows] == lane["success"]) or np.any(np.diff(start[rows]) <= 0):
            raise ValueError(f"Bad completion label or time order in vector teacher lane {number}")
        if lane["success"]:
            allowed = (np.all((duration > 0) & (duration <= 10))
                       and np.all(start[rows][1:] == accepted[rows][:-1])
                       and int(accepted[rows][-1]) == lane["accepted_ticks"]
                       and lane["rejected_candidate"] is None)
        else:
            tracked = lane["support"]
            times = [round(time * 500) for name in ("ascent_support_times_s", "descent_support_times_s")
                     for level in tracked[name] for time in level if time is not None]
            allowed = bool(times) and np.all(
                (duration == 10) & (accepted[rows] > min(times) - padding)
                & (start[rows] <= max(times) + padding)
                & (accepted[rows] <= lane["accepted_ticks"] - tail)
            )
            if require_body_contact and gait_ends[number] is not None:
                allowed = allowed and np.all(accepted[rows] <= gait_ends[number] - tail)
        if not allowed:
            raise ValueError(f"Unsafe or incomplete vector teacher lane {number}")
    # Reserve replay for every contributing lane and preserve its pre/post-support examples.
    strata = slot * 4 + 2 * complete.astype(int) + (next_levels > 0).astype(int)
    selected = sample_rows(strata, SEED, MAX_VECTOR_DEMONSTRATIONS)
    result = tuple(torch.from_numpy(arr[selected]) for arr in arrays)
    receipt = dict(manifest=manifest_ref, summary=summary_ref, archive=data_ref,
                   source_rows=count, selected_rows=len(selected),
                   selected_complete_rows=int(complete[selected].sum()),
                   selected_partial_rows=int((~complete[selected]).sum()),
                   selected_tread_rows=int((next_levels[selected] > 0).sum()),
                   selected_indices_sha256=sha256(selected.tobytes()).hexdigest())
    if require_body_contact:
        receipt.update(
            body_contact_status="MEASURED_GAIT_GUARDED",
            gait_rule_id=MEASURED_GAIT_RULE,
            checked_lanes=len(gait_ends),
            lanes_with_recorded_support_threshold_n=sum("support_threshold_n" in lane["support"]
                                                        for lane in reports.values()),
            gait_terminal_lanes=[number for number, tick in gait_ends.items() if tick is not None],
        )
    return result, receipt


def phase_counts(phase):
    return {name: int((phase == i).sum()) for i, name in enumerate(PHASES)}


@torch.no_grad()
def scores(model, holdout, demos):
    def error(rows):
        body, depth, label = rows[:3]
        residual = torch.cat([(model(b, d) - y).square().mean(dim=1)
                              for b, d, y in zip(body.split(256), depth.split(256), label.split(256))])
        return residual

    residual = error(holdout)
    result = dict(holdout_rmse=float(residual.mean().sqrt()), demonstration_rmse=float(error(demos).mean().sqrt()))
    result["holdout_phase_rmse"] = {name: float(residual[holdout[3] == i].mean().sqrt())
                                    for i, name in enumerate(PHASES) if (holdout[3] == i).any()}
    values = tuple(result["holdout_phase_rmse"].values())
    result["selection_loss"] = sum(values) / len(values) + .5 * result["demonstration_rmse"]
    return result


class StairRecovery:
    """Bounded rollout FIFO with independent sampling and a whole-rollout validation split.

    The caller owns the fixed verified teacher and any later guarded evaluation.
    CPU replay state is serializable independently of the student's optimizer.
    """

    def __init__(self, teacher, demo_manifest: Path, device):
        if teacher.training:
            raise ValueError("Pass the fixed teacher in evaluation mode")
        self.teacher = teacher
        self.device = torch.device(device)
        self.demos, self.demo_receipt = read_demo_manifest(Path(demo_manifest))
        self.partial_archive = None
        self.rollouts = deque(maxlen=WINDOW)
        self.next_sequence = 0

    @torch.inference_mode(False)
    @torch.no_grad()
    def observe(self, batch, *, source=None):
        """Retain a deterministic sample of actual decision observations from one sealed rollout."""
        size = len(batch["body_history"])
        if not size:
            return None
        phase, slot, ticks = rollout_phase(batch, size)
        sequence = self.next_sequence
        selected = sample_rows(phase, SEED + sequence)
        body = cpu_tensor(batch, "body_history", selected, BODY_SHAPE)
        depth = cpu_tensor(batch, "depth_history", selected, DEPTH_SHAPE)
        if ((depth < 0) | (depth > 1)).any():
            raise ValueError("Recovery source does not contain normalized depth observations")
        label = torch.cat([self.teacher(b.to(self.device), d.to(self.device)).cpu()
                           for b, d in zip(body.split(256), depth.split(256))]).detach().contiguous()
        if label.shape != (len(selected), *ACTION_SHAPE) or not torch.isfinite(label).all():
            raise ValueError("Invalid fixed teacher label in recovery sample")
        rows = dict(body=body, depth=depth, label=label, phase=torch.from_numpy(phase[selected]),
                    row_ids=torch.from_numpy(selected), slot=torch.from_numpy(slot[selected].astype(np.int64)),
                    tick=torch.from_numpy(ticks[selected].astype(np.int64)))
        receipt = dict(sequence=sequence, source=file_receipt(source) if source is not None else None,
                       source_rows=size, selected_rows=len(selected), original_phases=phase_counts(phase),
                       selected_phases=phase_counts(rows["phase"]), support_recorded="support_levels" in batch,
                       sha256=row_receipt(rows))
        self.rollouts.append((rows, receipt))
        self.next_sequence += 1
        return receipt

    def state_dict(self):
        return dict(version=1, next_sequence=self.next_sequence, rollouts=list(self.rollouts),
                    demo_manifest_sha256=self.demo_receipt["sha256"])

    def load_state_dict(self, state):
        permitted = {self.demo_receipt["sha256"]}
        permitted.update(self.demo_receipt.get("ancestor_manifest_sha256", []))
        if "base_manifest_sha256" in self.demo_receipt:
            permitted.add(self.demo_receipt["base_manifest_sha256"])
        if state["version"] != 1 or state["demo_manifest_sha256"] not in permitted:
            raise ValueError("Recovery state and verified demonstration manifest do not match")
        rollouts = state["rollouts"]
        identifiers = [int(log["sequence"]) for _, log in rollouts]
        if (len(rollouts) > WINDOW or identifiers != sorted(set(identifiers))
                or (identifiers and identifiers[-1] + 1 != state["next_sequence"])):
            raise ValueError("Invalid saved recovery FIFO sequence")
        for rows, receipt in rollouts:
            if len(rows["body"]) > MAX_ROWS_PER_ROLLOUT or row_receipt(rows) != receipt["sha256"]:
                raise ValueError("Invalid sample receipt in saved recovery FIFO")
        self.rollouts = deque(rollouts, maxlen=WINDOW)
        self.next_sequence = state["next_sequence"]

    @torch.inference_mode(False)
    @torch.enable_grad()
    def candidate(self, student):
        """Return a separately fitted clone and metrics, or None when a split or gain is unavailable."""
        provenance = dict(demo_manifest_sha256=self.demo_receipt["sha256"], demo_rows=len(self.demos[0]),
                          fitting_steps=0)
        if "body_contact_filter" in self.demo_receipt:
            provenance["body_contact_filter"] = self.demo_receipt["body_contact_filter"]
        if "vector_teacher" in self.demo_receipt:
            provenance["vector_teacher"] = self.demo_receipt["vector_teacher"]
        if len(self.rollouts) < 2:
            return None, dict(provenance, status="insufficient_rollouts", available=len(self.rollouts))
        recent = list(self.rollouts)
        keys = ("body", "depth", "label", "phase")
        train = tuple(torch.cat([data[key] for data, _ in recent[:-1]]).to(self.device) for key in keys)
        holdout = tuple(recent[-1][0][key].to(self.device) for key in keys)
        demos = tuple(t.to(self.device) for t in self.demos)
        from simulation.isaaclab.stair_partial_rehearsal import read_partial_rehearsal

        partial, partial_sources = read_partial_rehearsal(self.partial_archive, holdout)
        provenance["partial_rehearsal"] = dict(sources=partial_sources, rows_per_minibatch=16 if partial else 0,
                                               usage="supervised_candidate_only")
        if partial:
            partial = tuple(t.to(self.device) for t in partial)
        provenance.update(train_rollouts=[receipt for _, receipt in recent[:-1]],
                          heldout_rollout=recent[-1][1])
        phases = train[3].cpu()
        groups = [torch.nonzero(phases == i).flatten() for i in range(len(PHASES))]
        groups = [group for group in groups if len(group)]
        rng = torch.Generator(device="cpu").manual_seed(SEED + self.next_sequence)
        clone = deepcopy(student).eval()
        params = [parameter for parameter in clone.parameters() if parameter.requires_grad]
        if not params:
            raise ValueError("Recovery candidate requires a trainable student")
        optimizer = torch.optim.Adam(params, lr=FIT_LR)
        huber = nn.SmoothL1Loss(beta=.2)
        initial = scores(clone, holdout, demos)
        best, fitted = initial, None
        selected_step = 0
        for step in range(1, FIT_STEPS + 1):
            count = 64 // len(groups)
            train_ids = torch.cat([idx[torch.randint(len(idx), (count,), generator=rng)] for idx in groups])
            if "vector_teacher" in self.demo_receipt:
                historical = self.demo_receipt["historical_rows"]
                core_count = len(train_ids) // 2
                demo_ids = torch.cat((
                    torch.randint(historical, (core_count,), generator=rng),
                    torch.randint(historical, len(demos[0]), (len(train_ids) - core_count,), generator=rng),
                ))
            else:
                demo_ids = torch.randint(len(demos[0]), (len(train_ids),), generator=rng)
            train_ids, demo_ids = train_ids.to(self.device), demo_ids.to(self.device)
            inputs = [torch.cat((a[train_ids], b[demo_ids])) for a, b in zip(train[:3], demos)]
            if partial:
                sample = torch.randint(len(partial[0]), (16,), generator=rng).to(self.device)
                inputs = [torch.cat((batch, archived[sample])) for batch, archived in zip(inputs, partial)]
            optimizer.zero_grad(set_to_none=True)
            loss = huber(clone(*inputs[:2]), inputs[2])
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            if step % 8 == 0:
                current = scores(clone, holdout, demos)
                if current["selection_loss"] < best["selection_loss"]:
                    best, selected_step = current, step
                    fitted = {key: value.detach().clone() for key, value in clone.state_dict().items()}
        metrics = dict(provenance, fitting_steps=FIT_STEPS, initial=initial, selected=best,
                       selected_step=selected_step)
        if fitted is None:
            return None, dict(metrics, status="no_holdout_improvement")
        clone.load_state_dict(fitted)
        clone.zero_grad(set_to_none=True)
        return clone, dict(metrics, status="candidate")
