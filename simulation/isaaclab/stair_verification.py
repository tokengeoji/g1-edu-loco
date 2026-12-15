# Author: Codex (IIC)
"""Preregistered finish criteria for the continual guarded stair trainer."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
from random import Random
import subprocess
import time

from simulation.isaaclab.stair_course import (
    COLLIDER_TOLERANCE_M, GAIT_RULE_ID, GEOMETRY_PROFILE, HEIGHTS_M, HOLD_STEPS, KINDS, PHYSICS_DT, TRAIN_GOINGS_M, Course,
    compatible_course_source, strict_course_report_valid,
)
from simulation.isaaclab.stair_slip_replay import verify_safe_archive
from simulation.isaaclab.stair_command import command_protocol, verify_archived_commands

PROTOCOL = "stair-mean-tread-going-250-300mm-v1"
HELDOUT_GOINGS_M = (.265, .285)
TRIALS_PER_CONDITION = 32
Z_95 = 1.959963984540054
REQUIRED_LOWER = .80
RESET_TOLERANCE = .0005


def canonical_digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def actor_digest(state):
    digest = sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().numpy()
        digest.update(json.dumps((name, value.dtype.str, value.shape)).encode() + b"\0")
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def robust_plan():
    """Return the fixed trial and perturbation schedule before any test result exists."""
    trials = []
    goings = [("nominal", going) for going in TRAIN_GOINGS_M] + [("heldout", going) for going in HELDOUT_GOINGS_M]
    for (cohort, going), course, rise, index in product(goings, KINDS, HEIGHTS_M, range(TRIALS_PER_CONDITION)):
        rise_mm = round(rise * 1000)
        trial_id = f"{cohort}/{course}/{rise_mm:03d}/{round(going * 1000):03d}/{index:02d}"
        seed = int(sha256(f"{PROTOCOL}/{trial_id}".encode()).hexdigest()[:15], 16)
        random = Random(seed)
        approach = .85 if cohort == "nominal" else (.80, .90)[index % 2]
        trials.append(dict(id=trial_id, cohort=cohort, course=course, rise_mm=rise_mm, index=index, seed=seed,
                           approach_m=approach, going_m=going,
                           reset_delta=dict(x_m=random.uniform(-.03, .03), y_m=random.uniform(-.02, .02),
                                            yaw_rad=random.uniform(-math.radians(3), math.radians(3)))))
    return dict(schema=1, protocol=PROTOCOL, geometry_profile=GEOMETRY_PROFILE,
                gait_rule_id=GAIT_RULE_ID, actor="student_mean", reset_profile="release",
                decision=dict(statistic="every trial must pass; two-sided 95% Wilson lower bound per geometry",
                              n_per_condition=TRIALS_PER_CONDITION, minimum=REQUIRED_LOWER, allowed_failures=0,
                              batteries_per_identical_actor=1, early_stop=False),
                interpretation="Perturbed simulator resets for each listed direction, rise, and horizontal tread going",
                trials=trials)


def wilson_lower(successes, total):
    fraction = successes / total
    z_squared = Z_95 ** 2
    uncertainty = Z_95 * math.sqrt((fraction * (1 - fraction) + z_squared / (4 * total)) / total)
    return (fraction + z_squared / (2 * total) - uncertainty) / (1 + z_squared / total)


def validate_complete_lane(lane, trial):
    support = lane["support"]
    going = lane["course_geometry"]["geometry"]["going_m"]
    if ((lane["course"], round(float(lane["rise_m"]) * 1000), going) !=
            (trial["course"], trial["rise_mm"], trial["going_m"]) or lane.get("going_m", going) != going):
        raise ValueError(f"Course in archive differs from the plan: {trial['id']}")
    if support.get("gait_rule_id") != GAIT_RULE_ID or support.get("gait_checked_ticks") != lane["accepted_ticks"]:
        raise ValueError(f"Accepted-step gait evidence missing: {trial['id']}")
    if support.get("outcome") != lane["outcome"] or lane["outcome"] in (None, "interrupted", "collector_cut"):
        raise ValueError(f"Missing or inconsistent terminal outcome: {trial['id']}")
    if lane["outcome"] != "complete":
        return False
    kind = trial["course"]
    stopped = float(support["stopped_s"])
    if (not math.isfinite(stopped) or stopped + 1e-9 < HOLD_STEPS * PHYSICS_DT
            or stopped > lane["accepted_ticks"] * PHYSICS_DT + 1e-9 or support["gait_violation"] is not None
            or not strict_course_report_valid(support)
            or (kind != "down" and support["ascent_levels"] != 4)
            or (kind != "up" and support["descent_levels"] != 4)
            or (kind == "continuous" and (support["upper_support_s"] is None or support["upper_crossed_s"] is None))
            or lane.get("rejected_candidate") is not None or lane.get("guard_rejected", False)):
        raise ValueError(f"Inconsistent physical completion: {trial['id']}")
    return True


def checked_lane_geometry(lane, trial):
    course = Course(trial["course"], trial["rise_mm"] / 1000,
                    approach_m=trial["approach_m"], going_m=trial["going_m"])
    if (lane["course_geometry"]["geometry"] != course.truth
            or lane["course_geometry"].get("geometry_profile") != GEOMETRY_PROFILE):
        raise ValueError(f"Measured scene differs from preregistered geometry: {trial['id']}")
    measured = lane["course_geometry"]["collider_geometry"]
    if (measured["source"] != "enabled_usd_collision_cubes"
            or measured["tread_count"] != len(course.up_treads) + len(course.down_treads)):
        raise ValueError(f"Missing physical tread collision geometry: {trial['id']}")
    for field, target in (("adjacent_edge_spacing_range_m", trial["going_m"]),
                          ("tread_depth_range_m", trial["going_m"]), ("width_range_m", course.truth["width_m"])):
        bounds = measured[field]
        if len(bounds) != 2 or not all(math.isclose(value, target, abs_tol=COLLIDER_TOLERANCE_M, rel_tol=0.) for value in bounds):
            raise ValueError(f"Measured {field} differs from preregistered geometry: {trial['id']}")
    for field, flight in (("ascent_rises_m", course.up_treads), ("descent_drops_m", course.down_treads)):
        heights = measured.get(field)
        if (not isinstance(heights, list) or len(heights) != len(flight)
                or not all(math.isclose(h, course.rise_m, abs_tol=COLLIDER_TOLERANCE_M, rel_tol=0.) for h in heights)):
            raise ValueError(f"Measured {field} differs from preregistered geometry: {trial['id']}")
    base_x, base_y, base_yaw = lane["behavior_provenance"]["baseline_torso_xy_yaw"]
    x, y, _, w, qx, qy, qz = lane["initial_state"]["torso_pose"]
    yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    turn = math.remainder(yaw - base_yaw, 2 * math.pi)
    measured = (x - base_x, y - base_y, turn)
    requested = (trial["reset_delta"][key] for key in ("x_m", "y_m", "yaw_rad"))
    if any(not math.isfinite(a) or abs(a - b) > RESET_TOLERANCE for a, b in zip(measured, requested)):
        raise ValueError(f"Measured initial pose differs from independent reset: {trial['id']}")


def evidence_path(root, reference):
    path = (root / reference).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"Verification evidence is outside its candidate directory: {reference}")
    return path


def job_manifests(folder, references, cases, expected, model_sha, evaluator_sha):
    jobs = {}
    expected_case_ids = set(cases)
    covered = set()
    course_source = Path(__file__).with_name("stair_course.py")
    expected_course_sha = file_digest(course_source)
    for reference in references:
        path = evidence_path(folder, reference["path"])
        manifest = json.loads(path.read_text())
        gpu = manifest["gpu"]
        if (file_digest(path) != reference["sha256"] or path.parent in jobs
                or any(manifest.get(key) != expected[key] for key in ("plan_sha256", "checkpoint_sha256", "actor_sha256"))
                or manifest["optimizer_updates"] != 0 or manifest["env_yaml_sha256"] != model_sha
                or manifest["gait_rule_id"] != GAIT_RULE_ID
                or manifest["source_sha256"]["simulation/isaaclab/stair_robustness.py"] != evaluator_sha
                or not compatible_course_source(manifest["source_sha256"]["simulation/isaaclab/stair_course.py"],
                                                expected_course_sha, GAIT_RULE_ID)
                or any(manifest[key] != reference[key] for key in ("gpu", "isaac_sim", "torch"))
                or gpu["device"] != "cuda:0" or gpu["pci_bus"].upper() != "00000000:67:00.0"):
            raise ValueError(f"Independent evaluator job provenance differs from the verification candidate: {path}")
        trial_ids = {trial["id"] for trial in manifest["trials"]}
        if (covered & trial_ids or not trial_ids <= expected_case_ids or len(trial_ids) != len(manifest["trials"])
                or any(trial != cases[trial["id"]] for trial in manifest["trials"])):
            raise ValueError(f"Independent evaluator job differs from the preregistered schedule: {path}")
        jobs[path.parent] = manifest["trials"]
        covered.update(trial_ids)
    if covered != expected_case_ids:
        raise ValueError("Independent evaluator job records do not account for all fixed trials")
    return jobs


def validate_verification(folder, plan):
    """Resolve and verify all qualifying reports by exact behavior and preregistered trial identity."""
    folder = folder.resolve(strict=True)
    candidate = json.loads((folder / "candidate.json").read_text())
    receipt = json.loads((folder / "verification.json").read_text())
    plan_sha = canonical_digest(plan)
    checkpoint_sha = file_digest(folder / "behavior.pt")
    expected = dict(schema=1, plan_sha256=plan_sha, checkpoint_sha256=checkpoint_sha,
                    actor_sha256=candidate["actor_sha256"], policy_mode="student_mean")
    if any(candidate.get(key) != value or receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("Verification receipt identity does not match the candidate or current protocol")
    evaluator_sha = file_digest(Path(__file__).with_name("stair_robustness.py"))
    if (receipt["provenance"].get("evaluator_sha256") != evaluator_sha
            or receipt["provenance"].get("optimizer_updates") != 0):
        raise ValueError("Verification lacks the current independent evaluation job provenance")
    import torch

    behavior = torch.load(folder / "behavior.pt", map_location="cpu", weights_only=True)
    if actor_digest(behavior["mean_policy"]) != expected["actor_sha256"]:
        raise ValueError("Candidate actor fingerprint does not match the frozen checkpoint tensors")
    cases = {trial["id"]: trial for trial in plan["trials"]}
    jobs = job_manifests(folder, receipt["provenance"]["block_manifests"], cases, expected,
                         candidate["env_yaml_sha256"], evaluator_sha)
    episodes = receipt["episodes"]
    if len(episodes) != len(cases) or {episode["id"] for episode in episodes} != cases.keys():
        raise ValueError("Verification omitted, repeated, or substituted preregistered trials")
    caches = {}
    used = set()
    totals, wins = Counter(), Counter()
    for episode in episodes:
        case = cases[episode["id"]]
        path = evidence_path(folder, episode["archive"])
        slot = episode["slot"]
        if (path, slot) in used:
            raise ValueError("One physical episode was submitted more than once")
        used.add((path, slot))
        if path not in caches:
            digest = file_digest(path)
            archive = json.loads(path.read_text())
            job = next((jobs[parent] for parent in path.parents if parent in jobs), None)
            if (archive.get("checkpoint_sha256") != checkpoint_sha
                    or archive.get("behavior_policy_sha256") != expected["actor_sha256"]
                    or archive.get("policy_mode") != "student_mean" or archive.get("gait_rule_id") != GAIT_RULE_ID
                    or archive.get("archive_kind") != "all_started_episodes" or archive.get("status") != "recorded"
                    or job is None or archive.get("verification_trials") != job
                    or archive["reset_metadata"]["profile"] != plan["reset_profile"]):
                raise ValueError(f"Recorded policy or gait contract differs: {path}")
            data = archive["dataset"]
            dataset = evidence_path(folder, path.parent / data["path"])
            if file_digest(dataset) != data["sha256"]:
                raise ValueError(f"Linked actual simulator stream data changed: {dataset}")
            verify_archived_commands(dataset, archive, command_protocol())
            verify_safe_archive(path, archive)
            caches[path] = digest, archive
        archive_sha, archive = caches[path]
        if (archive_sha != episode["archive_sha256"] or slot < 0 or slot >= len(archive["lanes"])
                or archive["verification_trials"][slot] != case):
            raise ValueError(f"Verification row lacks its recorded trial evidence: {case['id']}")
        lane = archive["lanes"][slot]
        streams = lane["stream_rows"]
        if (lane["slot"] != slot or streams["physics"] != lane["accepted_ticks"]
                or streams["action"] != lane["policy_steps"] or streams["depth"] <= 0):
            raise ValueError(f"Verification archive does not contain complete measured clocks: {case['id']}")
        checked_lane_geometry(lane, case)
        stratum = (case["cohort"], case["course"], case["rise_mm"], case["going_m"])
        totals[stratum] += 1
        wins[stratum] += validate_complete_lane(lane, case)
    strata, passed = summarize_strata(totals, wins)
    return dict(**expected, verification_sha256=file_digest(folder / "verification.json"), passed=passed, strata=strata)


def summarize_strata(totals, wins):
    expected = {(cohort, kind, round(rise * 1000), going)
                for cohort, goings in (("nominal", TRAIN_GOINGS_M), ("heldout", HELDOUT_GOINGS_M))
                for kind in KINDS for rise in HEIGHTS_M for going in goings}
    strata = [dict(cohort=key[0], course=key[1], rise_mm=key[2], going_m=key[3], n=total,
                   successes=wins[key], wilson_lower=wilson_lower(wins[key], total))
              for key, total in sorted(totals.items())]
    passed = totals.keys() == expected and all(row["n"] == row["successes"] == TRIALS_PER_CONDITION
                                              and row["wilson_lower"] >= REQUIRED_LOWER for row in strata)
    return strata, passed


def worker_status(folder, **contents):
    temporary = folder / ".worker-status.pending"
    temporary.write_text(json.dumps(contents, indent=2) + "\n")
    temporary.replace(folder / "worker-status.json")


def follow_candidates(output):
    """Run the independent GPU evaluator as a separate worker while PPO owns its existing scene."""
    verification = output.resolve() / "verification"
    verification.mkdir(exist_ok=True)
    with (verification / ".worker.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(f"Waiting for frozen stair candidates in {verification / 'candidates'}", flush=True)
        _run_queued_candidates(verification / "candidates")


def _run_queued_candidates(candidates):
    root = Path(__file__).resolve().parents[2]
    evaluator = root / "simulation/isaaclab/stair_robustness.py"
    attempted = set()
    while True:
        for folder in sorted(candidates.glob("*"), key=lambda directory: directory.stat().st_mtime):
            if not (folder / "candidate.json").is_file() or (folder / "verification.json").is_file() or folder in attempted:
                continue
            attempted.add(folder)
            start = dict(worker_pid=os.getpid(), candidate=str(folder),
                         evaluator_sha256=file_digest(evaluator), started_utc=datetime.now(timezone.utc).isoformat())
            worker_status(folder, **start, status="running")
            print(f"Assessing preregistered robust stair candidate {folder}", flush=True)
            model = json.loads((folder / "candidate.json").read_text())["model_dir"]
            result = subprocess.run(["/isaac-sim/python.sh", str(evaluator),
                                     "--candidate", str(folder), "--model", model,
                                     "--headless", "--enable_cameras", "--device", "cuda:0"],
                                    cwd=root, check=False)
            sealed = not result.returncode and (folder / "verification.json").is_file()
            worker_status(folder, **start, status="receipt_written" if sealed else "incomplete", returncode=result.returncode,
                          finished_utc=datetime.now(timezone.utc).isoformat())
            if not sealed:
                print(f"Robust candidate evaluation exited {result.returncode}. Candidate remains pending: {folder}", flush=True)
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", required=True, type=Path, help="Continual training run output to monitor")
    follow_candidates(parser.parse_args().follow)
