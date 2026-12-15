"""Prepare an independently signed Round 3 fork of the private, byte-identical 325 state."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch
from simulation.isaaclab import stair_command_successor as deploy
from simulation.isaaclab.stair_ppo_optimizer import SYMMETRY_MODE
from simulation.isaaclab.stair_round2_launch import ENVIRONMENT, ROUND2, training_factors
from simulation.isaaclab.stair_slip import MATERIAL_GAIT_RULE_ID
from simulation.isaaclab.stair_supervise import optimizer_origin


RUN = "isaac-g1-official-stair-material-round3-ascent"
PARENT = Path("/workspace/runs") / ROUND2
CHECKPOINT = "b5027015fe7695da63834869e0ea3a1c38bdc0e716dd2b933e35e1ccde8705b1"
UPDATE = 325
PORT = 8777
DENSE = "swing-clearance-v1,heel-past-lip-v1"
CONTACT = "first-ascent-lip-v1"
FOLDER = "1hHCY_NFvawBSroW83tghn1i3vfk2iK7v"


def prepare(work, pin, preflight, *, version="v1"):
    run = RUN if version == "v1" else RUN + "-v2"
    contact = {"v1": CONTACT, "v2": "first-ascent-lip-v2"}[version]
    port = PORT if version == "v1" else PORT + 1
    work = work.resolve(strict=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=work, text=True).strip()
    if not preflight:
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "simulation"], cwd=work, check=True)
    if deploy.ROOT != work:
        raise ValueError("Load verified deploy helpers from the same checkout")
    parent = PARENT / "training"
    destination = PARENT.parent / run
    origin = deploy.verify(PARENT)
    manifest = deploy.read(parent / "manifest.json")
    receipt_file = PARENT / "drive-verified" / f"{UPDATE}-{CHECKPOINT}.json"
    receipt = deploy.read(receipt_file)
    if (origin["run"] != ROUND2 or origin["phase"]["training_environment"] != ENVIRONMENT
            or manifest["gait_rule_id"] != MATERIAL_GAIT_RULE_ID
            or receipt["remote_sha256"] != CHECKPOINT or receipt["sha256"] != CHECKPOINT
            or receipt["bytes"] != receipt["remote_bytes"] or receipt["bytes"] != pin.stat().st_size
            or receipt["parent_ids"] != [FOLDER] or receipt["shared"] is not False
            or [(p["type"], p["role"]) for p in receipt["permissions"]] != [("user", "owner")]
            or not receipt["sha256_verified_utc"] or deploy.sha(pin) != CHECKPOINT):
        raise ValueError("Wrong parent, release provenance or private checkpoint")
    payload = torch.load(pin, map_location="cpu", weights_only=True)
    p = payload["progress"]
    if (p["ppo_updates"] != UPDATE or p["checkpoint_sequence"] != UPDATE
            or p["training_command_curriculum"]["mode"] != "random-speed-entry-v5"
            or p["optimizer_schedule"] != SYMMETRY_MODE or not payload["optimizer"]["state"]
            or payload["optimizer"]["param_groups"][0]["schedule"] != SYMMETRY_MODE
            or payload["optimizer"]["param_groups"][0]["symmetry_profile"] != "mirror-v1"
            or p["optimizer_parent_sha256"] != origin["phase"]["parent_sha256"]):
        raise ValueError("Wrong parent optimizer, training mode or sequence")
    env = dict(ENVIRONMENT, G1_STAIR_DENSE_PROFILE=DENSE, G1_STAIR_TRAIN_CONTACT=contact)
    source_paths = [*work.glob("simulation/isaaclab/stair_*.py"), *work.glob("simulation/policy/training_prep/*.py")]
    sources = {str(src.relative_to(work)): deploy.sha(src) for src in source_paths}
    phase = dict(origin["phase"], parent_update=UPDATE, parent_sequence=UPDATE, parent_sha256=CHECKPOINT,
                 parent_optimizer=SYMMETRY_MODE, optimizer=SYMMETRY_MODE, inherited_curriculum=p["training_command_curriculum"],
                 previous_mode=p["training_command_curriculum"]["mode"], historical_optimizer_parent=p["optimizer_parent_sha256"],
                 parent_attestation_sha256=deploy.sha(PARENT / deploy.RECORD), additional_evaluations=[],
                 training_environment=env)
    with tempfile.TemporaryDirectory(dir=PARENT.parent, prefix=".round3-prepare-") as scratch:
        stage = Path(scratch) / "prepared"
        out = stage / "training"
        (out / "rolling").mkdir(parents=True)
        archive = stage / "optimizer-migration-v2"
        archive.mkdir()
        frozen = archive / f"checkpoint-{UPDATE}.pt"
        shutil.copyfile(pin, frozen)
        if deploy.sha(frozen) != CHECKPOINT:
            raise ValueError("Forked checkpoint bytes changed")
        os.link(frozen, out / "rolling" / f"checkpoint-{UPDATE % 2}.pt")
        shutil.copyfile(receipt_file, archive / "parent-drive.json")
        for name in ("training-command-curriculum.json", "training-approach.json", "training-heading-reward.json",
                     "material-parent.pt", "material-provenance.json", "verification/plan.json"):
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(parent / name, out / name)
        shutil.copytree(parent / "initialization-evidence", out / "initialization-evidence")
        marker = MATERIAL_GAIT_RULE_ID + ".json"
        rules = deploy.read(parent / marker)
        for key, file in (("slip_source_sha256","stair_slip.py"), ("contact_motion_sha256","stair_contact_motion.py")):
            if rules[key] != sources["simulation/isaaclab/" + file]:
                raise ValueError("Material point slip or contact kinematics changed")
        deploy.save(out / marker, dict(rules, course_sha256=sources[rules["course_source"]]))
        if deploy.read(out / "training-command-curriculum.json") != p["training_command_curriculum"]:
            raise ValueError("Curriculum changed")
        baseline = deploy.read(Path(__file__).with_name("inherited-325-panels.json"))
        if baseline["checkpoint_sha256"] != CHECKPOINT or baseline["seed"] != manifest["continual"]["seed"]:
            raise ValueError("Frozen panels refer to different weights or seed")
        for kind in ("nominal", "v5"):
            panel = baseline[kind]
            record = Path(panel["archived_record"])
            relative = Path(panel["source"]).relative_to(parent)
            raw = record.parents[len(relative.parts) - 1] / "partial-traces" / panel["receipt_relative"]
            if deploy.sha(record) != panel["record_sha256"] or deploy.sha(raw) != panel["receipt_sha256"]:
                raise ValueError("Inherited 325 evaluation changed")
            meta = deploy.read(raw)
            dataset = raw.parent / meta["dataset"]["path"]
            if (meta["policy_mode"] != "student_mean" or len(meta["lanes"]) != 75
                    or meta["checkpoint_sha256"] != CHECKPOINT or deploy.sha(dataset) != panel["npz_sha256"]):
                raise ValueError("Unverified frozen evaluation dataset")
            (out / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(record, out / relative)
            target = out / "partial-traces" / panel["receipt_relative"]
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(raw, target)
            os.link(dataset, target.parent / dataset.name)
        deploy.save(archive / "inherited-325-panels.json", baseline)
        launch = dict(deploy.read(PARENT / "adaptive-ppo-launch.json"), run=run, worktree=str(work), commit=commit,
                      live_port=port, parent_sequence=UPDATE, parent_update=UPDATE, parent_sha256=CHECKPOINT,
                      parent_drive_receipt=str(receipt_file), training_environment=env)
        deploy.save(stage / "adaptive-ppo-launch.json", launch)
        argv = list(manifest["argv"])
        for key, val in (("--live-port", str(port)), ("--output", str(destination / "training")),
                         ("--optimizer-parent-sha256", optimizer_origin(phase, CHECKPOINT))):
            argv[argv.index(key) + 1] = val
        factors = dict(training_factors(env), training_contact=contact)
        continual = dict(manifest["continual"], signal_factors=factors, dense_training_profile=DENSE)
        now = datetime.now(timezone.utc).isoformat()
        deploy.save(out / "manifest.json", dict(manifest, argv=argv, started_utc=now, source_commit=commit,
                    source_sha256=sources, command_successor=phase, signal_factors=factors, continual=continual,
                    live_url=f"http://127.0.0.1:{port}"))
        deploy.save(out / "session.json", dict(p, status="prepared"))
        template = PARENT.parent / deploy.SOURCE
        services = deploy.service_sources(template, work, namespace=run.removeprefix("isaac-"))
        # Both panels keep the original signed receipt and raw run ID. Permit the immutable
        # source checkpoint only on the declared parent panel while preserving all hash checks.
        watcher = "curriculum_evidence_watch.py"
        original = 'prepared.parent / "trace-checkpoints" / (digest+".pt")), "Unrelated checkpoint path")'
        parent_pin = PARENT / "training/trace-checkpoints" / (CHECKPOINT + ".pt")
        exception = (f'prepared.parent / "trace-checkpoints" / (digest+".pt")) or '
                     f'(update == {UPDATE} and digest == "{CHECKPOINT}" and rdigest == "{baseline["v5"]["receipt_sha256"]}" '
                     f'and checkpoint == Path("{parent_pin}")), "Unrelated checkpoint path")')
        if services[watcher].count(original) != 1 or deploy.sha(parent_pin) != CHECKPOINT:
            raise ValueError("Inherited native witness no longer has the verified source checkpoint")
        services[watcher] = services[watcher].replace(original, exception)
        compile(services[watcher], watcher, "exec")
        # The trainer's resume argument identifies the original optimizer migration, while
        # the fork checkpoint ID above authenticates the signed launch.
        line = "return script, parent"
        if services["health_watch.py"].count(line) != 1:
            raise ValueError("Unsupported supervisor process identity template")
        services["health_watch.py"] = services["health_watch.py"].replace(
            line, f'return script, "{optimizer_origin(phase, CHECKPOINT)}"')
        for name, code in services.items():
            (stage / name).write_text(code)
        sealed = [stage / "adaptive-ppo-launch.json", out / "manifest.json", frozen, archive / "parent-drive.json", archive / "inherited-325-panels.json",
                  *(stage / name for name in services),
                  *(out / name for name in (marker, "training-command-curriculum.json", "training-approach.json", "training-heading-reward.json"))]
        deploy.save(stage / deploy.RECORD, dict(schema=1, run=run, parent_run=ROUND2, phase=phase, source_commit=commit,
                    signed_utc=now, startup=argv, original_manifest_sha256=deploy.sha(parent / "manifest.json"),
                    service_template_run=template.name, parent_services_sha256={n:deploy.sha(template/n) for n in services},
                    signer="per-deployment ephemeral Ed25519", sealed_files_sha256={str(f.relative_to(stage)):deploy.sha(f) for f in sealed}))
        key = Path(scratch) / "private.pem"
        subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(key)], check=True)
        deploy.signature(stage, key)
        deploy.verify(stage)
        if not preflight:
            if destination.exists():
                raise FileExistsError(destination)
            stage.rename(destination)
        return dict(checkpoint_sha256=CHECKPOINT, source_commit=commit, parent_update=UPDATE, preflight=preflight)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("pin", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    args = parser.parse_args()
    print(prepare(args.work, args.pin, args.preflight, version=args.version))
