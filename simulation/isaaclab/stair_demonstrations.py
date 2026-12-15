# Author: Codex (IIC)
"""Load synchronized raw-action demonstrations from accepted SIM trajectories."""
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from simulation.policy.prepare import FILES

POLICY_DT = .02
PHYSICS_DT = .002
COMPLETE_OUTCOMES = {"complete", "landing_reached", "landing_stabilized"}
CLEAN_CUTS = {"smoke_step_budget", "collector_cut"}
COMPACT_RECEIPT = "8726232acfe8b3d9150d6e453f944343dd8430b9373a9f9d8d1aa6c0eadac2c5"
TERRAIN_KINDS = {"stairs": "up", "stairs_down": "down", "stairs_up_down": "continuous"}


@dataclass(frozen=True)
class Demonstration:
    episode_id: str
    group_id: str
    body_history: np.ndarray
    depth_history: np.ndarray
    raw_action: np.ndarray
    provenance: dict


def _json(path):
    with path.open() as stream:
        return json.load(stream)


def _file_sha(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_rows(path, digest):
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            yield json.loads(line)


def _group(engine, course, geometry, seed):
    # Runs at the same initial seed/course are grouped even if renderer version
    # or stochastic action noise changed between them.
    condition = (engine, course, geometry["riser_height_m"], geometry["going_m"],
                 geometry["step_count"], seed)
    return json.dumps(condition, separators=(",", ":"))


def _tensors(body, depth, raw, count):
    values = tuple(np.ascontiguousarray(v, dtype=np.float32) for v in (body, depth, raw))
    shapes = ((count, 768), (count, 8, 18, 32), (count, 29))
    for value, shape in zip(values, shapes):
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Expected a finite demonstration tensor of shape {shape}, received {value.shape}")
    if np.any((values[1] < 0.) | (values[1] > 1.)):
        raise ValueError("Depth history must be the normalized input recorded at inference")
    return values


def _safe_rows(end_time, accepted, outcome, accepted_stop, unsafe_tail_s):
    keep = accepted.copy()
    if outcome not in COMPLETE_OUTCOMES | CLEAN_CUTS:
        # Avoid learning a terminal action or the approach to a known failure.
        # Timing uses the end of the action so every labelled transition's 2 ms
        # candidates are contained within the admitted prefix.
        keep &= end_time <= accepted_stop - unsafe_tail_s + 1e-8
        keep[-1:] = False
    return keep


def _episode(engine, run_id, group, arrays, keep, accepted, *, outcome, files, **metadata):
    if not keep.any():
        return None
    identifier = f"{engine}:{run_id}"
    return Demonstration(
        identifier, group, *(value[keep] for value in arrays),
        provenance=dict(
            episode_id=identifier, group_id=group, run_id=run_id, source_engine=engine,
            outcome=outcome, reported_success=outcome in COMPLETE_OUTCOMES, hashes=files,
            policy_steps=len(keep), safe_rows=int(keep.sum()),
            rejected_action_rows=int((~accepted).sum()),
            unsafe_suffix_removed=int(np.count_nonzero(accepted & ~keep)),
            removed_rows=int((~keep).sum()), **metadata,
        ),
    )


def _isaac_episode(directory, manifest, unsafe_tail_s):
    summary_path = directory / "summary.json"
    summary = _json(summary_path)
    if summary["status"] != "RECORDED":
        return None
    run_id = summary["run_id"]
    count = summary["policy_steps"]
    outcome = summary["outcome"]
    policy_path = directory / "policy.jsonl"
    physics_path = directory / "physics.jsonl"
    hashes = dict(policy=sha256(), physics=sha256())
    rows = list(_json_rows(policy_path, hashes["policy"]))
    if count < 1 or len(rows) != count:
        raise ValueError("Isaac policy row count differs from the episode summary")
    previous = [0.] * 29
    for index, row in enumerate(rows):
        depth_ticks = row["depth_frame_ticks"]
        if (row["run_id"] != run_id or row["inference_id"] != index
                or row["tick"] != index * 10 or abs(row["time_s"] - index * POLICY_DT) > 1e-8
                or row["previous_raw_action"] != previous or len(depth_ticks) != 8
                or depth_ticks != sorted(depth_ticks) or depth_ticks[-1] > row["tick"]
                or len(row["body_history"]) != 1 or len(row["depth_history"]) != 1):
            raise ValueError("Isaac run IDs, policy IDs or policy timing disagree")
        previous = row["raw_action"]
    arrays = _tensors(
        [row["body_history"][0] for row in rows],
        [row["depth_history"][0] for row in rows],
        [row["raw_action"] for row in rows], count,
    )

    joint = manifest["joints"]
    lower = np.asarray(joint["position_lower_rad"])
    upper = np.asarray(joint["position_upper_rad"])
    velocity = np.asarray(joint["max_speed_rad_s"])
    effort = np.asarray(joint["max_motor_torque_nm"])
    accepted_candidates = []
    physics_count = np.zeros(count, dtype=int)
    rejected = np.zeros(count, dtype=bool)
    end_tick = np.zeros(count, dtype=int)
    accepted_tick = 0
    physics_step = 0
    seen_rejection = False
    for physics_step, row in enumerate(_json_rows(physics_path, hashes["physics"]), start=1):
        index = (physics_step - 1) // 10
        if (row["run_id"] != run_id or row["candidate_tick"] != physics_step or row["tick"] != physics_step
                or row["inference_id"] != index or index >= count or seen_rejection):
            raise ValueError("Isaac candidate timing, linkage or rejection is inconsistent")
        physics_count[index] += 1
        if row["accepted"] is True:
            if row["violations"]:
                raise ValueError("Isaac physics accepted a violation")
            candidate = row["candidate"]
            accepted_candidates.append([candidate[key] for key in ("q", "dq", "torque")])
            accepted_tick += 1
        elif row["accepted"] is False and row["violations"]:
            rejected[index] = seen_rejection = True
        else:
            raise ValueError("Isaac candidate has an invalid acceptance record")
        if row["accepted_tick"] != accepted_tick:
            raise ValueError("Isaac accepted clock advanced improperly")
        end_tick[index] = accepted_tick
    if accepted_candidates:
        q, dq, torque = np.asarray(accepted_candidates).transpose(1, 0, 2)
        if (q.shape[1] != 29 or not np.isfinite([q, dq, torque]).all()
                or np.any(q < lower) or np.any(q > upper)
                or np.any(np.abs(dq) > velocity) or np.any(np.abs(torque) > effort)):
            raise ValueError("Isaac accepted state exceeds recorded joint bounds")
    if (physics_step != summary["candidate_ticks"] or accepted_tick != summary["accepted_ticks"]
            or seen_rejection != (outcome == "hardware_limit_exceeded") or (physics_count == 0).any()
            or not np.array_equal(end_tick, [row["end_tick"] for row in rows])):
        raise ValueError("Isaac summary differs from the required linked candidate record")
    accepted = ~rejected
    keep = _safe_rows(end_tick * PHYSICS_DT, accepted, outcome, accepted_tick * PHYSICS_DT, unsafe_tail_s)
    course = summary["course"]
    geometry = course["geometry"]
    return _episode(
        "isaac", run_id, _group("isaac", course["kind"], geometry, manifest.get("seed")),
        arrays, keep, accepted, outcome=outcome,
        files=dict(policy_sha256=hashes["policy"].hexdigest(), physics_sha256=hashes["physics"].hexdigest(),
                   summary_sha256=_file_sha(summary_path)),
        source_path=str(directory), course=course["kind"], rise_m=geometry["riser_height_m"],
        seed=manifest.get("seed"), source_commit=manifest["source_commit"],
        model_sha256=manifest["weights_sha256"], accepted_physics_steps=accepted_tick,
        unsafe_tail_s=unsafe_tail_s, full_trajectory=True,
    )


def _isaac_directories(paths):
    directories = set()
    for path in paths:
        path = Path(path).resolve(strict=True)
        if path.is_file():
            if path.name != "policy.jsonl":
                raise ValueError(f"Expected an Isaac session, episode, or policy.jsonl: {path}")
            directories.add(path.parent)
        elif (path / "policy.jsonl").is_file():
            directories.add(path)
        else:
            found = sorted(path.rglob("policy.jsonl"))
            if not found:
                raise ValueError(f"No Isaac trajectories in {path}")
            directories.update(p.parent for p in found)
    return sorted(directories)


def _mujoco_episode(path, unsafe_tail_s):
    directory = path.parent
    manifest_path = directory / "manifest.json"
    physics_path = directory / "physics_steps.npz"
    terrain_path = directory / "terrain.json"
    manifest = _json(manifest_path)
    if manifest["status"] == "INVALID":
        return None
    if (manifest["status"] != "COMPLETE" or manifest["model_sha256"] != FILES
            or manifest["physics_dt_s"] != PHYSICS_DT or manifest["policy_dt_s"] != POLICY_DT):
        raise ValueError("MuJoCo trace lacks the completed, fingerprinted Stair policy contract")
    run_id, outcome = manifest["run_id"], manifest["outcome"]
    geometry = _json(terrain_path)["design"]
    if geometry["terrain"] not in TERRAIN_KINDS:
        return None
    kind = TERRAIN_KINDS[geometry["terrain"]]
    with np.load(path, allow_pickle=False) as policy, np.load(physics_path, allow_pickle=False) as physics:
        count = len(policy["time_s"])
        if count == 0:
            return None
        if (str(policy["run_id"].item()) != run_id or count != manifest["inferences"]
                or not np.array_equal(policy["inference_id"], np.arange(count))
                or not np.allclose(policy["time_s"], np.arange(count) * POLICY_DT, rtol=0., atol=2e-7)):
            raise ValueError("MuJoCo run ID, policy IDs or policy timing disagree")
        arrays = _tensors(policy["body_history"], policy["encoder_input"], policy["action"], count)
        indices, flags, times = (physics[name] for name in ("inference_id", "accepted", "time_post_s"))
        if (not (indices.shape == flags.shape == times.shape == (manifest["candidate_steps"],))
                or flags.dtype != np.bool_ or not np.array_equal(np.unique(indices), np.arange(count))
                or (np.diff(indices) < 0).any() or np.count_nonzero(flags) != manifest["accepted_steps"]
                or not np.allclose(times, (np.arange(len(times)) + 1) * PHYSICS_DT, rtol=0., atol=2e-7)
                or not flags[:-1].all() or (not flags[-1]) != (outcome == "hardware_limit_exceeded")):
            raise ValueError("MuJoCo candidate linkage, timing or rejection is inconsistent")
        for name in ("position_margin_rad", "velocity_margin_rad_s", "torque_margin_nm"):
            if name in physics.files:
                margins = physics[name][flags]
                if margins.shape != (int(flags.sum()), 29) or not np.isfinite(margins).all() or (margins < 0.).any():
                    raise ValueError(f"MuJoCo accepted candidate has an invalid {name}")
        accepted = np.ones(count, dtype=bool)
        accepted[indices[~flags]] = False
        last_candidate = np.r_[np.flatnonzero(np.diff(indices)), len(times) - 1]
        end_times = times[last_candidate]
        keep = _safe_rows(end_times, accepted, outcome, flags.sum() * PHYSICS_DT, unsafe_tail_s)
    return _episode(
        "mujoco", run_id, _group("mujoco", kind, geometry, manifest.get("seed")), arrays, keep, accepted,
        outcome=outcome, source_path=str(directory), course=kind, rise_m=geometry["riser_height_m"],
        seed=manifest.get("seed"), source_commit=manifest.get("source_commit"),
        model_sha256=manifest["model_sha256"], accepted_physics_steps=manifest["accepted_steps"],
        unsafe_tail_s=unsafe_tail_s, full_trajectory=True,
        files=dict(policy_sha256=_file_sha(path), physics_sha256=_file_sha(physics_path),
                   manifest_sha256=_file_sha(manifest_path), terrain_sha256=_file_sha(terrain_path)),
    )


def _compact_sample(path):
    if _file_sha(path) != COMPACT_RECEIPT:
        raise ValueError(f"Only the recorded, accepted M0-05-final.npz compact sample is eligible: {path}")
    with np.load(path, allow_pickle=False) as sample:
        if sample["accepted"].item() is not True:
            raise ValueError("MuJoCo compact sample contains a rejected physics candidate")
        run_id = str(sample["run_id"].item())
        arrays = _tensors(sample["body_history"][None], sample["encoder_input"][None], sample["action"][None], 1)
        index = int(sample["inference_id"].item())
        time_s = float(sample["time_s"].item())
    accepted = np.ones(1, dtype=bool)
    geometry = dict(riser_height_m=.05, going_m=.35, step_count=4)
    return _episode(
        "mujoco", run_id, _group("mujoco", "up", geometry, None), arrays, accepted, accepted,
        outcome="landing_reached", files=dict(policy_sha256=COMPACT_RECEIPT), source_path=str(path),
        course="up", rise_m=.05, seed=None, model_sha256=FILES, full_trajectory=False,
        sample_inference_id=index, sample_time_s=time_s,
    )


def _insert(episodes, episode):
    current = episodes.get(episode.episode_id)
    if current is None:
        episodes[episode.episode_id] = episode
        return
    digest = episode.provenance["hashes"]["policy_sha256"]
    if current.provenance["hashes"]["policy_sha256"] != digest:
        identifier = f"{episode.episode_id}:{digest[:12]}"
        episodes[identifier] = replace(episode, episode_id=identifier,
                                       provenance=dict(episode.provenance, episode_id=identifier))


def load_demonstrations(isaac_sessions, mujoco_inputs, *, unsafe_tail_s=.30):
    """Return independent episode records; pass each group_id as one split unit."""
    if not math.isfinite(unsafe_tail_s) or unsafe_tail_s < 0:
        raise ValueError("Unsafe failure tail must be finite and nonnegative")
    episodes = {}
    for directory in _isaac_directories(isaac_sessions):
        manifest_path = directory.parent / "manifest.json"
        manifest = _json(manifest_path)
        if (manifest.get("weights_sha256") != FILES or manifest.get("optimizer_updates") != 0
                or (manifest.get("physics_hz"), manifest.get("policy_hz"), manifest.get("depth_hz")) != (500, 50, 30)):
            raise ValueError(f"Isaac source has a different or unverified clock or model: {manifest_path}")
        episode = _isaac_episode(directory, manifest, unsafe_tail_s)
        if episode is not None:
            episode.provenance["manifest_sha256"] = _file_sha(manifest_path)
            _insert(episodes, episode)

    native, samples = set(), set()
    for value in mujoco_inputs:
        path = Path(value).resolve(strict=True)
        if path.is_dir():
            found = list(path.rglob("policy_steps.npz"))
            if not found:
                raise ValueError(f"No complete MuJoCo policy trace under {path}")
            native.update(found)
        elif path.name == "policy_steps.npz":
            native.add(path)
        else:
            samples.add(path)
    for path in sorted(native):
        episode = _mujoco_episode(path, unsafe_tail_s)
        if episode is not None:
            _insert(episodes, episode)
    for path in sorted(samples):
        episode = _compact_sample(path)
        episodes.setdefault(episode.episode_id, episode)
    if not episodes:
        raise ValueError("No usable, accepted demonstration rows were found")
    return list(episodes.values())
