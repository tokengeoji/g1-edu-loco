"""Stage or verify a separate compact layout continuation of the official material PPO."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from datetime import UTC
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODE = "compact-yz-v1"
ENV = {
    "G1_STAIR_SAFE_FINISH": "1",
    "G1_STAIR_MATERIAL_PHASE": "1",
    "G1_STAIR_SLIP_ESTIMATOR": "material-displacement-v2",
    "G1_STAIR_COMMAND_PROTOCOL": "operator-clock-v1",
    "G1_STAIR_LANE_LAYOUT": MODE,
}
CONTRACT = "docs/experiments/2026-12-09-hiking-reproduction/hardware-capability.csv"
SCHEDULES = ("training-command-curriculum.json", "training-heading-reward.json", "training-approach.json")


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p, value):
    with p.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def require(check, reason):
    if not check:
        raise ValueError(reason)


def runtime_env(code):
    env = {k: v for k, v in os.environ.items() if not k.startswith("G1_STAIR_")}
    return dict(env, **ENV, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(code))


def pin_runtime(source, code, parent):
    delta = read(HERE / "compact-source-delta.json")
    for rel, old in parent["source_sha256"].items():
        require(digest(source / rel) == old, f"Material manifest differs from {rel}")
    for item in delta:
        require(digest(source / item["path"]) == item["before"], "Unexpected layout patch base")
    subprocess.run(
        ["git", "clone", "--quiet", "--local", "--shared", "--no-checkout", str(source), str(code)], check=True
    )
    commit = subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
    require(commit == parent["source_commit"], "Material source commit mismatch")
    shutil.copytree(
        source / "simulation",
        code / "simulation",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
    )
    (code / CONTRACT).parent.mkdir(parents=True)
    shutil.copyfile(source / CONTRACT, code / CONTRACT)
    subprocess.run(["git", "apply", "--check", str(HERE / "compact-continuation.patch")], cwd=code, check=True)
    subprocess.run(["git", "apply", str(HERE / "compact-continuation.patch")], cwd=code, check=True)
    for item in delta:
        require(digest(code / item["path"]) == item["after"], f"Pinned source mismatch in {item['path']}")
    inventory = {
        str(p.relative_to(code)): digest(p) for p in sorted((code / "simulation").rglob("*")) if p.is_file()
    }
    inventory[CONTRACT] = digest(code / CONTRACT)
    return inventory


def geometry(old, panel):
    require(len(panel["lanes"]) == len(old) == 75, "Missing lanes")
    result = []
    for slot, (course, lane) in enumerate(zip(old, panel["lanes"], strict=True)):
        actual = lane["course_geometry"]
        collider = actual["collider_geometry"]
        require(lane["slot"] == slot and collider["lane_layout"] == MODE, "Wrong lane or layout")
        require(
            actual["command_protocol"] == "random-speed-entry-v3"
            and actual["command_experiment"]
            == {"mode": "random-speed-entry-v3", "seed": panel["seed"], "rollout": 0}
            and course["command_protocol"] == "operator-clock-v1",
            "Command overlay mismatch",
        )
        require(
            all(
                actual[k] == v for k, v in course.items() if k not in ("collider_geometry", "command_protocol")
            ),
            f"Course, guard or speed changed in slot {slot}",
        )
        result.append(dict(course, collider_geometry=collider))
    return result


def prepare(parent, checkpoint, sha, sealed, source, destination):
    import torch

    parent, checkpoint, sealed, source, destination = [
        p.resolve() for p in (parent, checkpoint, sealed, source, destination)
    ]
    require(
        not destination.exists()
        and not destination.is_relative_to(parent.parent)
        and checkpoint.is_relative_to(parent),
        "Use a new run outside the parent and a material parent checkpoint",
    )
    manifest = read(parent / "manifest.json")
    phase = manifest["material_phase"]
    proof = read(sealed)
    require(
        manifest.get("layout_phase") is None
        and manifest.get("recovery") is None
        and "lane_layout" not in manifest["continual"]
        and manifest["physical_envs"] == 75
        and all(c["collider_geometry"]["lane_layout"] == "legacy" for c in manifest["courses"]),
        "Expected legacy material run",
    )
    require(
        proof["lane_layout"] == MODE
        and proof["arm"] == "random-speed-entry-v3"
        and proof["seed"] == manifest["seed"]
        and proof["rollout"] == proof["optimizer_steps"] == 0,
        "Require a sealed compact material geometry panel",
    )
    receipt = Path(proof["receipt"])
    require(digest(receipt) == proof["receipt_sha256"], "Damaged panel receipt")
    panel = read(receipt)
    data = receipt.with_name(panel["dataset"]["path"])
    require(digest(data) == panel["dataset"]["sha256"] == proof["dataset_sha256"], "Damaged raw panel")
    require(
        panel["gait_rule_id"] == phase["gait_rule_id"]
        and panel["status"] == "recorded"
        and panel["checkpoint_sha256"] == proof["checkpoint_sha256"]
        and panel["policy_mode"] == "student_mean",
        "Wrong gait or incomplete geometry evidence",
    )
    courses = geometry(manifest["courses"], panel)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "phase"
        stage.mkdir()
        code = stage / "source"
        training = stage / "training"
        training.mkdir()
        inventory = pin_runtime(source, code, manifest)
        shutil.copyfile(checkpoint, training / "layout-parent.pt")
        require(digest(training / "layout-parent.pt") == sha, "Checkpoint changed or hash mismatch")
        saved = torch.load(training / "layout-parent.pt", map_location="cpu", weights_only=True)
        state = saved["progress"]
        require(
            state["material_phase"] == phase
            and state["gait_rule_id"] == phase["gait_rule_id"]
            and state["status"] not in ("completed", "interrupted")
            and state["physical_envs"] == 75
            and not saved.get("recovery_state")
            and not saved.get("recovery_decision"),
            "Parent is outside scope",
        )
        require(
            read(parent / SCHEDULES[0]) == state["training_command_curriculum"]
            and state["training_command_curriculum"]["mode"] == "random-speed-entry-v3"
            and read(parent / SCHEDULES[1]) == state["training_heading_reward"],
            "Mismatched command or reward phase",
        )
        require(
            state["initialization_mode"] == manifest["official_initialization"]["mode"]
            and state["command_protocol"] == manifest["official_initialization"]["command_protocol"]
            and (
                "official_initialization" not in saved
                or saved["official_initialization"] == manifest["official_initialization"]
            ),
            "Wrong official policy lineage",
        )
        layout = {
            "schema": 1,
            "from_layout": "legacy",
            "to_layout": MODE,
            "parent_update": state["ppo_updates"],
            "parent_sequence": state["checkpoint_sequence"],
            "parent_sha256": sha,
        }
        rolling = training / "rolling"
        rolling.mkdir()
        os.link(training / "layout-parent.pt", rolling / f"checkpoint-{state['checkpoint_sequence'] % 2}.pt")
        for name in SCHEDULES:
            shutil.copyfile(parent / name, training / name)
        shutil.copytree(parent / "initialization-evidence", training / "initialization-evidence")
        shutil.copyfile(parent / "material-provenance.json", training / "material-provenance.json")
        argv = list(manifest["argv"])
        argv[argv.index("--output") + 1] = str(destination / "training")
        child = dict(
            manifest,
            argv=argv,
            live_url=None,
            courses=courses,
            continual=dict(manifest["continual"], lane_layout=MODE),
            layout_phase=layout,
            source_sha256={k: inventory[k] for k in manifest["source_sha256"]},
        )
        # Distinguish the inherited session start timestamp from this layout phase's preparation.
        from datetime import datetime

        child["started_utc"] = datetime.now(UTC).isoformat()
        write(training / "manifest.json", child)
        write(training / "session.json", dict(state, status="prepared", layout_phase=layout))
        write(stage / "source-hashes.json", inventory)
        shutil.copyfile(__file__, stage / "verify.py")
        handoff = {
            "layout": layout,
            "parent_checkpoint": str(checkpoint),
            "parent_manifest": str(parent / "manifest.json"),
            "parent_manifest_sha256": digest(parent / "manifest.json"),
            "child_manifest_sha256": digest(training / "manifest.json"),
            "code_inventory_sha256": digest(stage / "source-hashes.json"),
            "delta_sha256": digest(HERE / "compact-continuation.patch"),
            "source_commit": manifest["source_commit"],
            "raw_geometry_receipt": str(receipt),
            "raw_geometry_sha256": digest(receipt),
            "raw_geometry_checkpoint": proof["checkpoint_sha256"],
            "protocol": {k: digest(training / k) for k in SCHEDULES},
            "env": ENV,
            "optimizer_steps": state["optimizer_steps"],
            "transitions": state["transitions"],
            "rollouts_attempted": state["rollouts_attempted"],
            "command": ["/isaac-sim/python.sh", "-u", *argv],
        }
        write(stage / "compact-lineage.json", handoff)
        subprocess.run(
            ["/isaac-sim/python.sh", str(stage / "verify.py"), "verify", str(stage)],
            env=runtime_env(code),
            cwd=code,
            check=True,
        )
        stage.rename(destination)
    return handoff


def verify(run):
    import torch

    from simulation.isaaclab import stair_official as official
    from simulation.isaaclab import stair_train as train
    from simulation.isaaclab.stair_contact_motion import MATERIAL, configured_estimator
    from simulation.isaaclab.stair_heading_phase import load_heading_phase
    from simulation.isaaclab.stair_lane_layout import lane_layout
    from simulation.isaaclab.stair_material_phase import verify_state
    from simulation.isaaclab.stair_random_command import load_curriculum
    from simulation.isaaclab.stair_slip import (
        LEGACY_SAFE_GAIT_RULE_ID,
        MATERIAL_GAIT_RULE_ID,
    )

    code = run / "source"
    training = run / "training"
    record = read(run / "compact-lineage.json")
    manifest = read(training / "manifest.json")
    require(
        Path(train.__file__).resolve().is_relative_to(code.resolve())
        and lane_layout() == MODE
        and train.GAIT_RULE_ID == MATERIAL_GAIT_RULE_ID
        and configured_estimator() == MATERIAL,
        "Incorrect runtime or source",
    )
    require(
        digest(run / "source-hashes.json") == record["code_inventory_sha256"]
        and digest(training / "manifest.json") == record["child_manifest_sha256"],
        "Invalid source or manifest digest",
    )
    for rel, sha in read(run / "source-hashes.json").items():
        require(digest(code / rel) == sha, f"Source changed since preparation: {rel}")
    for name, sha in record["protocol"].items():
        require(digest(training / name) == sha, f"Changed schedule: {name}")
    require(
        digest(Path(record["parent_manifest"])) == record["parent_manifest_sha256"], "Parent manifest changed"
    )
    parent = training / "layout-parent.pt"
    layout = manifest["layout_phase"]
    require(
        digest(parent) == record["layout"]["parent_sha256"] and layout == record["layout"],
        "Wrong material parent",
    )
    selected, saved, errors = train.load_rolling_checkpoint(training)
    require(not errors, "Unreadable rolling checkpoint")
    progress = saved["progress"]
    original = torch.load(parent, map_location="cpu", weights_only=True)
    if progress["checkpoint_sequence"] == layout["parent_sequence"]:
        require(digest(selected) == layout["parent_sha256"], "Wrong layout bootstrap")
        verify_state(original, saved)
    else:
        require(
            progress.get("layout_phase") == layout
            and progress["checkpoint_sequence"] > layout["parent_sequence"],
            "Mixed layout lineage",
        )
    train.check_phase_lineage(progress, manifest)
    require(
        progress["material_phase"] == manifest["material_phase"]
        and progress["gait_rule_id"] == train.GAIT_RULE_ID,
        "Incorrect gait",
    )
    require(
        train.nominal_width(
            manifest["continual"],
            dict(read(Path(record["parent_manifest"]))["continual"], lane_layout=lane_layout()),
            False,
        )
        == 75,
        "Changed contract",
    )
    for index in (0, 1):
        official.verify_prior_boundary(
            training / "initialization-evidence", index, 75, expected_gait=LEGACY_SAFE_GAIT_RULE_ID
        )
    model = Path(manifest["argv"][manifest["argv"].index("--model") + 1])
    require(
        official.provenance(model, train.GAIT_RULE_ID) == manifest["official_initialization"], "Wrong model"
    )
    require(
        load_heading_phase(training, progress, selected, digest) == progress["training_heading_reward"]
        and load_curriculum(training, progress, selected, digest) == progress["training_command_curriculum"],
        "Command or heading mismatch",
    )
    net = train.StairMeanPolicy(model)
    critic = train.make_critic("cpu")
    log_std = torch.nn.Parameter(torch.empty_like(saved["log_std"]))
    net.load_state_dict(saved["mean_policy"], strict=True)
    critic.load_state_dict(saved["critic"], strict=True)
    with torch.no_grad():
        log_std.copy_(saved["log_std"])
    adam = torch.optim.Adam([*net.parameters(), *critic.parameters(), log_std], lr=official.INITIAL_LR)
    adam.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["torch_rng"])
    verify_state(
        saved,
        {
            "mean_policy": net.state_dict(),
            "critic": critic.state_dict(),
            "log_std": log_std.detach(),
            "optimizer": adam.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": saved["cuda_rng"].clone(),
        },
    )
    print(
        json.dumps(
            {
                "verified": True,
                "update": progress["ppo_updates"],
                "checkpoint_sha256": digest(selected),
                "source_files": len(read(run / "source-hashes.json")),
                "parent_copy_identical": digest(parent) == layout["parent_sha256"],
                "native_cpu_model_adam_rng_roundtrip": True,
                "cuda_rng_state_bytes": saved["cuda_rng"].numel(),
                "nominal_width": 75,
                "layout": lane_layout(),
                "gait_rule_id": train.GAIT_RULE_ID,
            }
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    build = sub.add_parser("prepare")
    for name in ("parent", "checkpoint", "panel", "source", "destination"):
        build.add_argument("--" + name, type=Path, required=True)
    build.add_argument("--sha256", required=True)
    for task in ("verify", "launch"):
        sub.add_parser(task).add_argument("run", type=Path)
    args = cli.parse_args()
    if args.action == "prepare":
        print(
            json.dumps(
                prepare(args.parent, args.checkpoint, args.sha256, args.panel, args.source, args.destination),
                indent=2,
            )
        )
    else:
        import sys

        run = args.run.resolve()
        code = run / "source"
        os.environ.update(ENV)
        sys.path.insert(0, str(code))
        verify(run)
        if args.action == "launch":
            require(
                read(run / "training/session.json")["status"] not in ("interrupted", "completed"),
                "Preserve terminal session state",
            )
            command = read(run / "compact-lineage.json")["command"]
            os.chdir(code)
            os.execve(command[0], command, runtime_env(code))
