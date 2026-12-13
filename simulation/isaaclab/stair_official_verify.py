# Author: Codex (IIC)
"""Verify release ONNX parity on measured inputs and subsequent PPO parameter updates."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simulation.isaaclab.stair_episode_archive import file_sha256, restore_depth_history
from simulation.isaaclab.stair_official import INITIAL_LR, validate_zero
from simulation.isaaclab.stair_policy import _contract_rows
from simulation.isaaclab.stair_train import INITIAL_STD, TARGET_KL, replace_json
from simulation.isaaclab.stair_verification import actor_digest
from simulation.policy.prepare import FILES
from simulation.policy.training_prep.stair_network import StairMeanPolicy

TOLERANCE = 1e-5


def inputs(path):
    q = json.loads(path.read_text())
    dataset = path.with_name(q["dataset"]["path"])
    if file_sha256(path) != path.parent.name or file_sha256(dataset) != q["dataset"]["sha256"]:
        raise ValueError("Archive content address mismatch")
    contract = _contract_rows()
    order = [name for name, _ in sorted(contract.items(), key=lambda row: int(row[1]["actor_index"]))]
    if set(q["physics_joint_order"]) != set(order) or len(order) != 29:
        raise ValueError("Archive and release joint identities differ")
    keys = ("episode_tick", "depth_history_frame_ids", "depth_history_frame_ticks", "depth_history_sha256", "body_history", "behavior_mean")
    with np.load(dataset, allow_pickle=False) as data:
        action = {key: data["action_" + key] for key in keys}
        slots = data["action_slot"]
        frames = {key: data[key] for key in ("depth_exposure_tick", "depth_frame_id", "depth_processed")}
        camera_slots = data["depth_slot"]
    for lane in q["lanes"]:
        active = np.flatnonzero(slots == lane["slot"])
        if not len(active):
            raise ValueError("Empty inference lane")
        rows = active[np.unique([0, len(active) // 2, len(active) - 1])]
        acts = {key: value[rows] for key, value in action.items()}
        camera = {key: value[camera_slots == lane["slot"]] for key, value in frames.items()}
        measured = restore_depth_history(acts, camera)
        for t, body, depth, recorded in zip(acts["episode_tick"], acts["body_history"], measured, acts["behavior_mean"]):
            yield order, dict(slot=lane["slot"], course=lane["course"], rise_m=lane["rise_m"],
                              going_m=lane["going_m"], episode_tick=int(t)), body[None], depth[None], recorded


def onnx_parity(model, receipt, checkpoint=None):
    import onnxruntime as ort

    imported = StairMeanPolicy(model)
    expected_actor = actor_digest(imported.state_dict())
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        validate_zero(saved, expected_actor, INITIAL_STD)
        net = StairMeanPolicy()
        net.load_state_dict(saved["mean_policy"], strict=True)
    else:
        net = imported
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    encoder, actor = (ort.InferenceSession(str(model / "exported" / name), opts, providers=["CPUExecutionProvider"])
                      for name in ("0-depth_encoder.onnx", "actor.onnx"))
    raw = json.loads(receipt.read_text())
    compare_deployed = raw["policy_mode"] == "student_mean" and raw["behavior_policy_sha256"] == expected_actor
    cases = []
    per_joint = np.zeros(29)
    with torch.no_grad():
        for order, info, body, depth, recorded in inputs(receipt):
            latent, = encoder.run(None, {"input": depth})
            mean, = actor.run(None, {"input": np.concatenate([body, latent], axis=1)})
            b, d = torch.from_numpy(body), torch.from_numpy(depth)
            predicted = net(b, d).numpy()
            per_joint = np.maximum(per_joint, np.abs(predicted - mean)[0])
            if compare_deployed:
                info["native_action_max_abs"] = float(np.abs(recorded - mean[0]).max())
            cases.append(dict(**info, raw_action_max_abs=float(np.abs(predicted - mean).max()),
                              latent_max_abs=float(np.abs(latent - net.encoder(d).numpy()).max())))
    max_action = float(per_joint.max())
    max_latent = max(row["latent_max_abs"] for row in cases)
    max_native = max((row["native_action_max_abs"] for row in cases), default=None) if compare_deployed else None
    return dict(mode="checkpoint_zero" if checkpoint else "import_preflight", torch=str(torch.__version__),
                onnxruntime=ort.__version__, inference_device="CPU", onnx_sha256=FILES,
                checkpoint_sha256=file_sha256(checkpoint) if checkpoint else None,
                mean_policy_sha256=actor_digest(net.state_dict()), receipt_sha256=file_sha256(receipt),
                dataset_sha256=json.loads(receipt.read_text())["dataset"]["sha256"], joint_order=order,
                tolerance_abs=TOLERANCE, tolerance_relative=0, observations=len(cases), actions_per_observation=29,
                max_abs_raw_action=max_action, max_abs_encoder_latent=max_latent, per_joint_max_abs=per_joint.tolist(),
                max_abs_recorded_native_action=max_native,
                raw_action_passed=max_action <= TOLERANCE and (max_native is None or max_native <= TOLERANCE), cases=cases)


def update_proof(base, candidate, run):
    before, after = (torch.load(path, map_location="cpu", weights_only=True) for path in (base, candidate))
    groups = {}
    for group in ("actor", "encoder", "critic", "log_std"):
        if group == "log_std":
            a, b = {"log_std": before[group]}, {"log_std": after[group]}
        elif group == "critic":
            a, b = before[group], after[group]
        else:
            a, b = [{k: v for k, v in ck["mean_policy"].items() if k.startswith(group + ".")}
                    for ck in (before, after)]
        groups[group] = {key: float((b[key] - value).abs().max()) for key, value in a.items()}
    state = after["optimizer"]["state"]
    steps = [int(v["step"].item()) for v in state.values()]
    from simulation.isaaclab.stair_ppo_optimizer import MODE as ADAPTIVE, PREVIOUS_MODE, PREVIOUS_SPLIT_MODE, SYMMETRY_MODE, WARMUP_ROLLOUTS
    layout = after["optimizer"]["param_groups"]
    critic_names = ["critic." + k for k in after["critic"]]
    warmup = len(layout) in (2, 3)
    if warmup:
        policy_group, critic_group = layout[:2]
        if len(layout) == 2:
            legacy = (policy_group.get("schedule") == PREVIOUS_MODE and policy_group.get("role") == "actor_encoder_scale"
                      and len(policy_group["params"]) == len(after["mean_policy"]) + 1)
            if not legacy:
                raise ValueError("Unexpected two-group first warm-up")
        else:
            if (policy_group.get("schedule") not in (ADAPTIVE, PREVIOUS_SPLIT_MODE, SYMMETRY_MODE) or policy_group.get("role") != "actor_encoder"
                    or layout[2].get("role") != "log_std" or len(layout[2]["params"]) != 1
                    or len(policy_group["params"]) != len(after["mean_policy"]) or policy_group.get("warmup_total") != WARMUP_ROLLOUTS):
                raise ValueError("Unexpected three-group first warm-up")
        ids = [pid for group in layout for pid in group["params"]]
        if (critic_group.get("role") != "critic" or policy_group.get("warmup_remaining") != WARMUP_ROLLOUTS - 1
                or len(set(ids)) != len(ids)):
            raise ValueError("Invalid critic-only warm-up checkpoint")
        parameter_order, param_ids = critic_names, critic_group["params"]
    else:
        parameter_order = list(after["mean_policy"]) + critic_names + ["log_std"]
        single, = layout
        param_ids = single["params"]
    moments = {}
    for name, param_id in zip(parameter_order, param_ids, strict=True):
        item = state[param_id]
        moments[name] = dict(exp_avg_max_abs=float(item["exp_avg"].abs().max()),
                             exp_avg_sq_max=float(item["exp_avg_sq"].max()),
                             finite=bool(item["exp_avg"].isfinite().all() and item["exp_avg_sq"].isfinite().all()))
    step = after["progress"]["optimizer_steps"]
    training = next(row for path in (run / "progress.jsonl", run / "progress.previous.jsonl") if path.exists()
                    for line in path.read_text().splitlines() if (row := json.loads(line)).get("event") == "ppo_update"
                    and row["ppo_updates"] == 1)
    evidence = dict(baseline_sha256=file_sha256(base), candidate_sha256=file_sha256(candidate),
                    first_ppo_updates=after["progress"]["ppo_updates"], transitions=after["progress"]["transitions"],
                    bootstrap_adam_states=len(before["optimizer"]["state"]), updated_adam_states=len(state),
                    optimizer_steps=step, adam_steps=steps, per_tensor_max_abs_change=groups, adam_moments=moments,
                    post_update_exact_kl=training["post_update_exact_kl"], kl_limit=TARGET_KL,
                    initial_lr=INITIAL_LR, accepted_lr=training["learning_rate"],
                    next_learning_rate=training["next_learning_rate"],
                    rejected_ppo_candidates=training["rejected_ppo_candidates"])
    changed_groups = {"critic"} if warmup else set(groups)
    weights_ok = all(
        np.isfinite(delta) and (delta > 0 if group in changed_groups else delta == 0)
        for group, changes in groups.items() for delta in changes.values())
    expected_kl = training["post_update_exact_kl"]
    evidence.update(first_update_role="critic_warmup" if warmup else "joint_ppo",
                    updated_components=sorted(changed_groups))
    evidence["passed"] = bool(after["progress"]["ppo_updates"] == 1 and before["progress"]["ppo_updates"] == 0
                              and not before["optimizer"]["state"] and set(state) == set(param_ids)
                              and steps == [step] * len(parameter_order)
                              and all(m["finite"] and m["exp_avg_max_abs"] > 0 and m["exp_avg_sq_max"] > 0 for m in moments.values())
                              and step > 0 and weights_ok and training.get("critic_only", False) == warmup
                              and (expected_kl == 0 if warmup else 0 <= expected_kl <= TARGET_KL))
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--checkpoint-zero", type=Path)
    parser.add_argument("--checkpoint-one", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    record = onnx_parity(args.model, args.receipt, args.checkpoint_zero)
    if args.checkpoint_one:
        record["first_optimizer_update"] = update_proof(args.checkpoint_zero, args.checkpoint_one,
                                                        args.checkpoint_zero.parent)
    replace_json(args.output, record)
    print(json.dumps({k: v for k, v in record.items() if k not in ("cases", "per_joint_max_abs", "joint_order")}))
    if not record["raw_action_passed"] or not record.get("first_optimizer_update", {}).get("passed", True):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
