# Author: Codex (IIC)
"""Provenance and immutable evaluation boundaries for official stair fine-tuning."""
import json
import math
import os
from hashlib import sha256
from pathlib import Path

import torch

from simulation.isaaclab.stair_command import OPERATOR_CLOCK_PROTOCOL, command_protocol
from simulation.isaaclab.stair_episode_archive import file_sha256
from simulation.isaaclab.stair_slip import LEGACY_SAFE_GAIT_RULE_ID, SAFE_GAIT_RULE_ID
from simulation.isaaclab.stair_verification import actor_digest
from simulation.policy.prepare import FILES, ZIP_HASH, URL, verify

MODE = "author-stair-onnx-finetune-v1"
INITIAL_LR = 3e-5
BASELINE = "official-baseline.json"
CANDIDATE = "official-candidate-0001.json"


def provenance(model, gait_rule):
    if command_protocol() != OPERATOR_CLOCK_PROTOCOL or gait_rule != SAFE_GAIT_RULE_ID:
        raise ValueError("Official fine-tuning requires operator-clock-v1 and G1_STAIR_SAFE_FINISH=1")
    files = {}
    for name, expected in FILES.items():
        data = verify((model / name).read_bytes(), expected)
        files[name] = dict(path=name, sha256=sha256(data).hexdigest())
    return dict(mode=MODE, archive_sha256=ZIP_HASH, release_url=URL, files=files,
                command_protocol=OPERATOR_CLOCK_PROTOCOL, gait_rule_id=LEGACY_SAFE_GAIT_RULE_ID,
                trainable=["actor", "encoder", "critic", "log_std"], teacher=False,
                fresh_critic=True, fresh_adam=True, initial_learning_rate=INITIAL_LR)


def validate_zero(checkpoint, expected_actor, initial_std):
    progress = checkpoint["progress"]
    if (any(progress[key] != 0 for key in ("ppo_updates", "optimizer_steps", "transitions"))
            or checkpoint["optimizer"]["state"] or progress.get("initialization_mode") != MODE
            or progress.get("command_protocol") != OPERATOR_CLOCK_PROTOCOL
            or actor_digest(checkpoint["mean_policy"]) != expected_actor
            or not torch.equal(checkpoint["log_std"].cpu(),
                               torch.full((29,), math.log(initial_std)))):
        raise ValueError("The bootstrap must contain the official mean actor/encoder, fresh scale and empty Adam")


def pin_boundary(output, source, index, live_digest, sync):
    target = output / f"checkpoint-{index:04d}.pt"
    if not target.exists():
        os.link(source, target)
        sync(output)
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if (payload["progress"]["ppo_updates"] != index
            or actor_digest(payload["mean_policy"]) != live_digest):
        raise ValueError("Pinned checkpoint and current actor disagree at official evaluation boundary")
    return target, payload


def seal_boundary(output, checkpoint, index, actor_sha, nominal_width, replace_json):
    rec = json.loads((output / "latest-evaluation.json").read_text())
    digest = file_sha256(checkpoint)
    archive = rec["primary_metadata"]["episode_archive"]
    if (rec["ppo_updates"] != index or rec["checkpoint_sha256"] != digest or not rec["student_only"]
            or rec["gait_rule_id"] != SAFE_GAIT_RULE_ID or len(rec["primary"]) != nominal_width
            or len(rec["required"]) != nominal_width or archive["behavior_policy_sha256"] != actor_sha
            or archive["checkpoint_sha256"] != digest or archive["status"] != "recorded"
            or archive["policy_mode"] != "student_mean" or archive["started_slots"] != nominal_width):
        raise ValueError("Incomplete official frozen nominal evaluation")
    receipt = output / "partial-traces" / archive["receipt_path"]
    if file_sha256(receipt) != archive["receipt_sha256"]:
        raise ValueError("Official evaluation receipt SHA mismatch")
    raw = json.loads(receipt.read_text())
    if (raw["dataset"]["sha256"] != archive["dataset_sha256"]
            or raw["checkpoint_sha256"] != digest or raw["behavior_policy_sha256"] != actor_sha
            or not receipt.with_name(raw["dataset"]["path"]).is_file()):
        raise ValueError("Official evaluation raw archive does not match the checkpoint")
    record = dict(initialization_mode=MODE, command_protocol=OPERATOR_CLOCK_PROTOCOL,
                  gait_rule_id=rec["gait_rule_id"], ppo_updates=index, checkpoint_path=checkpoint.name,
                  checkpoint_sha256=digest, actor_sha256=actor_sha, nominal_lanes=nominal_width,
                  covered=rec["covered"], required=rec["required"], archive=archive)
    name = output / (BASELINE if index == 0 else CANDIDATE)
    if name.is_file() and json.loads(name.read_text()) != record:
        raise ValueError("Conflicting official evaluation already exists")
    if not name.is_file():
        replace_json(name, record)


def verify_prior_boundary(output, index, nominal_width, expected_gait=SAFE_GAIT_RULE_ID):
    name = output / (BASELINE if index == 0 else CANDIDATE)
    rec = json.loads(name.read_text())
    archive = rec["archive"]
    pin = output / f"checkpoint-{index:04d}.pt"
    if (rec["ppo_updates"] != index or rec["checkpoint_path"] != pin.name
            or rec["checkpoint_sha256"] != file_sha256(pin)
            or rec["command_protocol"] != OPERATOR_CLOCK_PROTOCOL or rec["nominal_lanes"] != nominal_width
            or rec["gait_rule_id"] != expected_gait or archive["checkpoint_sha256"] != rec["checkpoint_sha256"]
            or file_sha256(output / "partial-traces" / archive["receipt_path"]) != archive["receipt_sha256"]):
        raise ValueError("Invalid preceding official evaluation boundary")


def write_bootstrap_provenance(checkpoint, saved, model, origin, seed, initial_std, make_critic, replace_json):
    from simulation.policy.training_prep.stair_network import StairMeanPolicy

    # The constructor initializes torch modules on CPU, then imports the two ONNX
    # graphs. Reproduce the exact CPU constructor sequence without touching PPO RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        imported = StairMeanPolicy(model)
        fresh_critic = make_critic("cpu")
    validate_zero(saved, actor_digest(imported.state_dict()), initial_std)
    if any(not torch.equal(saved["critic"][name].cpu(), tensor)
           for name, tensor in fresh_critic.state_dict().items()):
        raise ValueError("The bootstrap critic differs from the seed's fresh constructor")
    named = {"encoder": list(imported.encoder.named_parameters()), "actor": list(imported.actor.named_parameters()),
             "critic": list(fresh_critic.named_parameters()), "log_std": [("log_std", saved["log_std"])]}
    groups = {group: dict(tensors=len(pairs), parameters=sum(v.numel() for _, v in pairs),
                          names=[name for name, _ in pairs]) for group, pairs in named.items()}
    adam, = saved["optimizer"]["param_groups"]
    if adam["params"] != list(range(sum(g["tensors"] for g in groups.values()))) or adam["lr"] != INITIAL_LR:
        raise ValueError("The bootstrap Adam differs from the official trainable tensor list or learning rate")
    rec = dict(schema=1, checkpoint=checkpoint.name, checkpoint_sha256=file_sha256(checkpoint),
               original_files={key: dict(absolute_path=str((model / key).resolve(strict=True)), sha256=value["sha256"])
                               for key, value in origin["files"].items()},
               official_initialization=origin, seed=seed, student_constructor="StairMeanPolicy(model_dir)",
               actor_encoder_sha256=actor_digest(imported.state_dict()), critic_constructor="make_critic",
               fresh_seeded_critic_exact=True, critic_sha256=actor_digest(fresh_critic.state_dict()),
               log_std_constructor="nn.Parameter(torch.full((29,), math.log(INITIAL_STD)))", initial_std=initial_std,
               optimizer="torch.optim.Adam", optimizer_step_states=len(saved["optimizer"]["state"]),
               trainable_groups_in_optimizer_order=groups, initial_learning_rate=adam["lr"],
               ppo_updates=saved["progress"]["ppo_updates"], optimizer_steps=saved["progress"]["optimizer_steps"],
               transitions=saved["progress"]["transitions"], teacher=False)
    sidecar = checkpoint.with_suffix(".provenance.json")
    if sidecar.exists() and json.loads(sidecar.read_text()) != rec:
        raise ValueError("The official bootstrap provenance already exists with a different identity")
    if not sidecar.exists():
        replace_json(sidecar, rec)
    return rec
