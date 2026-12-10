# Author: Codex (IIC)
"""Replay two recorded actor inputs offline and audit the two guarded native rollouts."""
import argparse
import csv
import hashlib
import inspect
import json
from math import comb, prod
from pathlib import Path
import re

import numpy as np
import torch
import yaml
from instinct_rl.modules.moe import MoeLayer


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_rows(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare_arrays(old, new, name):
    if old.shape != new.shape or old.dtype != new.dtype:
        raise ValueError(f"shape/dtype mismatch: {name}")
    if not np.issubdtype(old.dtype, np.inexact):
        np.testing.assert_array_equal(old, new, err_msg=name)
        return 0.
    np.testing.assert_array_equal(np.isnan(old), np.isnan(new), err_msg=name)
    np.testing.assert_array_equal(np.isposinf(old), np.isposinf(new), err_msg=name)
    np.testing.assert_array_equal(np.isneginf(old), np.isneginf(new), err_msg=name)
    valid = np.isfinite(old)
    return float(np.max(np.abs(old[valid].astype(np.float64) - new[valid]), initial=0.))


def compare_repeat(old, new):
    rows = []
    for name in ("native-signals.npz", "trace.npz"):
        with np.load(old / name) as before, np.load(new / name) as after:
            if set(before.files) != set(after.files):
                raise ValueError(f"missing signals in {name}")
            for key in before.files:
                maximum = compare_arrays(before[key], after[key], key)
                rows.append(dict(case=new.name, file=name, field=key, max_abs_difference=maximum))
    return rows


def audit(path, limit_path):
    report = json.loads((path / "joints.json").read_text())
    meta = json.loads((path / "diagnostic.json").read_text())
    names = json.loads((path / "native-signals.json").read_text())
    rejected = report["rejected"]
    assert rejected["phase"] == "before_actuation"
    joint = rejected["joint"]
    j = report["joint_names"].index(joint)
    a = names["action_target_names"].index(joint)
    steps = report["accepted_physics_steps"]
    summary = dict(run_id=path.name, case=meta["case"],
                   seed=42 if meta["case"] != "author" else "upstream default",
                   tile=report["initial_terrain"]["origin_tile_type"], steps=steps, joint=joint,
                   field=rejected["field"], event_time_s=rejected["time_s"],
                   rejected_value=rejected["value"], lower=rejected["lower"], upper=rejected["upper"])
    with np.load(path / "trace.npz") as trace, np.load(path / "native-signals.npz") as signals:
        for bundle in (trace, signals):
            assert bundle["episode_id"].item() == path.name
        assert len(signals["after_time_s"]) == steps
        np.testing.assert_array_equal(trace["candidate_start_s"], signals["before_time_s"])
        np.testing.assert_array_equal(trace["raw_action"], signals["actor_output"])
        assert len(trace["candidate_start_s"]) == steps + 1
        rows = []
        for i, t in enumerate(trace["candidate_start_s"]):
            k = np.searchsorted(trace["policy_time_s"], t, side="right") - 1
            assert k >= 0
            applied = signals["after_actuator_force_nm"][i, j] if i < steps else ""
            rows.append(dict(run_id=path.name, physics_candidate=i, time_s=t, policy_tick=k,
                             joint=joint, q_rad=trace["pre_q_rad"][i, j], dq_rad_s=trace["pre_dq_rad_s"][i, j],
                             action=trace["raw_action"][k, a], request_rad=trace["request_rad"][i, j],
                             delay_source_step=trace["delayed_source_physics_step"][i, j],
                             delayed_rad=trace["delayed_rad"][i, j],
                             pre_solver_sample_nm=signals["before_actuator_force_nm"][i, j],
                             pd_demand_nm=signals["requested_pd_torque_nm"][i, j],
                             joint_cap_pd_nm=signals["native_capped_pd_torque_nm"][i, j],
                             after_actuation_nm=applied, accepted=i < steps))
        summary.update(policy_calls=len(trace["raw_action"]), captures=len(signals["capture_time_s"]),
                       unique_used_images=len(np.unique(signals["policy_term_capture_ids"])),
                       post_step_foot_contacts=int(np.count_nonzero(signals["after_foot_contact"])),
                       cap_vs_solver_max_abs_nm_full29=float(np.max(np.abs(
                           signals["native_capped_pd_torque_nm"][:steps] - signals["after_actuator_force_nm"]
                       ))) if steps else None)
        if digest(limit_path) != report["limits_file_sha256"]:
            raise ValueError("Limit file differs from the guarded run")
        limits = json.loads(limit_path.read_text())
        if [r["joint"] for r in limits] != report["joint_names"]:
            raise ValueError("Limit file and telemetry disagree on joint order")
        lo, hi, speed = np.array([[r["lower_rad"], r["upper_rad"], r["max_speed_rad_s"]] for r in limits]).T
        allowance = speed * report["policy_period_s"]
        violations = []
        for field in ("request_rad", "delayed_rad"):
            value = trace[field][-1]
            previous = trace[field][-2] if steps else trace["pre_q_rad"][0]
            for quantity, samples, lower, upper in (
                    ("absolute", value, lo, hi), ("delta", value - previous, -allowance, allowance)):
                for index in np.flatnonzero((samples < lower) | (samples > upper)):
                    violations.append(dict(run_id=path.name, time_s=rejected["time_s"], signal=field,
                                           quantity=quantity, joint=limits[index]["joint"], value=samples[index],
                                           lower=lower[index], upper=upper[index]))
    return summary, rows, violations


@torch.inference_mode()
def attribute(path, data, out):
    meta = json.loads((path / "diagnostic.json").read_text())
    for name in ("model_57000.pt", "params/agent.yaml", "params/env.yaml"):
        if digest(data / name) != meta["assets"][name]:
            raise ValueError(f"Native release asset mismatches the run: {name}")
    config = yaml.safe_load((data / "params/agent.yaml").read_text())["policy"]
    names = json.loads((path / "native-signals.json").read_text())
    joint = "left_ankle_roll_joint"
    j = names["action_target_names"].index(joint)
    env_cfg = yaml.load((data / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
    scale, = [float(v) for k, v in env_cfg["actions"]["joint_pos"]["scale"].items() if re.fullmatch(k, joint)]
    with np.load(path / "native-signals.npz") as s:
        x = s["actor_input"]
        actual = s["actor_output"]
        assert x.shape == (2, 896)
        assert actual.shape == (2, 29)
        np.testing.assert_array_equal(x[:, -128:], s["depth_embedding"])
        np.testing.assert_array_equal(s["policy_term_capture_ids"][0], s["policy_term_capture_ids"][1])
        np.testing.assert_array_equal(s["encoder_input"][0], s["encoder_input"][1])
        np.testing.assert_array_equal(s["depth_embedding"][0], s["depth_embedding"][1])
        np.testing.assert_array_equal(s["policy_term_actions"][0], np.zeros(29))
        np.testing.assert_array_equal(s["policy_term_actions"][1], actual[0])
        np.testing.assert_allclose(scale * actual[:, j], s["scaled_target_before_clip_rad"][:, j], rtol=0, atol=1e-6)
        np.testing.assert_array_equal(s["scaled_target_after_clip_rad"][:, j], s["scaled_target_before_clip_rad"][:, j])
        np.testing.assert_array_equal(s["encoder_bias_rad"][:, j], np.zeros(2))
    actor = MoeLayer(x.shape[1], config["num_moe_experts"], actual.shape[1], config["activation"],
                     config["actor_hidden_dims"], config["moe_gate_hidden_dims"]).eval()
    state = torch.load(data / "model_57000.pt", weights_only=True, map_location="cpu")["model_state_dict"]
    actor.load_state_dict({k.removeprefix("actor."): v for k, v in state.items() if k.startswith("actor.")})
    segments = [(k, prod(shape)) for k, shape in meta["obs_segments"].items() if k != "depth_image"]
    segments.append(("depth_embedding", 128))
    assert sum(n for _, n in segments) == x.shape[1]
    # f(S) uses the real second-tick values only for S and actual first-tick values elsewhere.
    # This is a static query of the frozen actor, never a policy or sensor sample for physics.
    count = len(segments)
    hybrid = np.repeat(x[:1], 1 << count, axis=0)
    masks = np.arange(len(hybrid))
    start = 0
    input_changes = []
    for i, (_, n) in enumerate(segments):
        block = slice(start, start + n)
        hybrid[(masks & (1 << i)) != 0, block] = x[1, block]
        input_changes.append(float(np.max(np.abs(x[1, block] - x[0, block]))))
        start += n
    # The depth group is identical. Evaluate duplicate vectors just once to avoid
    # counting floating point batch variation as contribution from an unchanged input.
    unique, inverse = np.unique(hybrid, axis=0, return_inverse=True)
    y = actor(torch.from_numpy(unique)).numpy()[inverse]
    observed = y[[0, -1]]
    np.testing.assert_allclose(observed, actual, rtol=0, atol=1e-5)
    outputs = []
    for i, (name, n) in enumerate(segments):
        bit = 1 << i
        delta = sum((y[m | bit].astype(float) - y[m]) / (count * comb(count - 1, m.bit_count()))
                    for m in range(len(y)) if not m & bit)
        outputs.append(delta)
    outputs = np.array(outputs)
    np.testing.assert_allclose(outputs.sum(axis=0), y[-1] - y[0], rtol=0, atol=1e-6)
    write_rows(out / "actor-groups.csv", [
        dict(group=name, dimensions=n, max_abs_input_change=input_changes[i],
             first_to_second_single_group_action_delta=float(y[1 << i, j] - y[0, j]),
             second_tick_group_held_at_first_action=float(y[-1 ^ (1 << i), j]),
             second_tick_group_held_at_first_target_rad=float(y[-1 ^ (1 << i), j]) * scale,
             mean_marginal_action_delta=outputs[i, j])
        for i, (name, n) in enumerate(segments)])
    # Resolve the 232-dimensional previous-action term while holding all other
    # second-tick inputs fixed. The only changed slot for this pair must be the newest.
    action_group = [name for name, _ in segments].index("actions")
    offset = sum(n for _, n in segments[:action_group])
    history = x[:, offset:offset + 232].reshape(2, 8, 29)
    np.testing.assert_array_equal(history[0, :-1], history[1, :-1])
    held = np.repeat(x[1:2], 29, axis=0)
    columns = offset + 7 * 29 + np.arange(29)
    held[np.arange(29), columns] = x[0, columns]
    held_y = actor(torch.from_numpy(held)).numpy()
    write_rows(out / "previous-action-joints.csv", [
        dict(previous_action_joint=name, second_tick_ankle_roll_action=float(held_y[i, j]),
             second_tick_ankle_roll_target_rad=float(held_y[i, j]) * scale,
             target_change_from_actual_rad=float(held_y[i, j] - actual[1, j]) * scale)
        for i, name in enumerate(names["action_target_names"])])
    np.savez_compressed(out / "actor-replay.npz", masks=masks, groups=[name for name, _ in segments],
                        observed_input=x, observed_output=actual, hybrid_output=y,
                        grouped_mean_marginal_delta=outputs, action_names=names["action_target_names"])
    return dict(actor_replay_device="cpu", cpu_threads=torch.get_num_threads(), torch=torch.__version__,
                actor_source_sha256=digest(Path(inspect.getfile(MoeLayer))), model_sha256=meta["assets"]["model_57000.pt"],
                actor_max_abs_endpoint_error=float(np.max(np.abs(observed - actual))),
                group_combinations=len(y), distinct_actor_inputs=len(unique), real_ankle_actions=actual[:, j].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prior", type=Path, help="earlier full-trace seed-42 pair")
    parser.add_argument("--limits", type=Path, default=Path("/workspace/docs/experiments/2026-12-07-paper-original/edu29-limits.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=True)
    summaries, rows, repeats, violations = [], [], [], []
    for name in ("author", "stairs", "stairs-reset-target"):
        summary, samples, rejected = audit(args.raw / name, args.limits)
        summaries.append(summary)
        rows.extend(samples)
        violations.extend(rejected)
        if args.prior and name != "author":
            repeats.extend(compare_repeat(args.prior / name, args.raw / name))
    write_rows(args.output / "guard-trials.csv", summaries)
    write_rows(args.output / "guard-samples.csv", rows)
    write_rows(args.output / "all-terminal-position-violations.csv", violations)
    if repeats:
        write_rows(args.output / "repeat-comparison.csv", repeats)
    replay = attribute(args.raw / "stairs-reset-target", args.data, args.output)
    (args.output / "actor-check.json").write_text(json.dumps(replay, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
