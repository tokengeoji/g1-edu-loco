"""Prepare and verify a separately supervised, checkpoint-bound Stair command phase."""
import argparse
from datetime import datetime, timezone
import hashlib
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RUN = "isaac-g1-official-stair-material-round1-v5"
SOURCE = "isaac-g1-official-stair-ft-v1-material-v2"
NAMESPACE = "g1-official-stair-material-round1-v5"
WATCHERS = ("supervise.py", "health_watch.py", "publish_checkpoint.py", "drive_backup.py",
            "fixed_evaluation_metrics.py", "curriculum_evidence_watch.py")
RECORD = "successor-attestation.json"


def due_evaluations(update, cadence, *, curriculum, material, successor=None, force=False):
    phase = successor or material or curriculum
    boundary = phase is not None and update in (phase["parent_update"], phase["parent_update"] + 1)
    if successor and update in successor.get("additional_evaluations", ()):
        boundary = True
    diagnostic = bool(curriculum and (boundary or update % cadence == 0))
    nominal = bool(force or (successor and boundary) or (update > 0 and update % cadence == 0))
    return diagnostic, nominal


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def fixed_phase_cadence(source):
    """Qualify both newly recorded fork boundaries using the original native nominal scorer."""
    substitutions = {
        'first = manifest["material_phase"]["parent_update"]':
            'first = manifest["command_successor"]["parent_update"]',
        '(update != first and (update < first or update%step))':
            '(update < first or (update not in (first, first + 1, *manifest["command_successor"].get("additional_evaluations", ())) and update % step != 0))',
    }
    for old, new in substitutions.items():
        if source.count(old) != 1:
            raise ValueError("Unsupported parent nominal metrics cadence")
        source = source.replace(old, new)
    return source


def service_sources(parent, work, *, namespace=NAMESPACE, bounded=False):
    """Retain the validated parent services with child-local names, paths and phase boundaries."""
    service = {name: (parent / name).read_text() for name in WATCHERS}
    for name, text in service.items():
        # This is a quoted path in all parent templates. Refuse unsupported path characters.
        if not re.fullmatch(r"[a-zA-Z0-9_./-]+", str(work)):
            raise ValueError("Worktree path is unsuitable for service templates")
        service[name] = text.replace("/workspace/g1-material-phase-285", str(work))
    def replace(name, prior, new):
        if service[name].count(prior) != 1:
            raise ValueError(f"Parent service template changed: {name}")
        service[name] = service[name].replace(prior, new)

    replace("drive_backup.py", "g1-official-stair-material-v2-ppo-", namespace + "-ppo-")
    replace("drive_backup.py", 'shared=meta["shared"], drive_file_id=file_id',
            'shared=meta["shared"], parent_ids=meta["parent_ids"], permissions=meta["permissions"], drive_file_id=file_id')
    replace("publish_checkpoint.py", "g1-official-stair-material-v2-ppo-latest.pt", namespace + "-ppo-latest.pt")
    replace("publish_checkpoint.py", "state['ppo_updates'] == 286", "state['ppo_updates'] == fork_update + 1")
    replace("publish_checkpoint.py", "previous['ppo_updates'] == 285", "previous['ppo_updates'] == fork_update")
    replace("publish_checkpoint.py", "if previous and sequence <",
            "fork_update = json.loads((training / 'manifest.json').read_text())['command_successor']['parent_update']\n    if previous and sequence <")
    for suffix in ("history.csv", "latest-conditions.csv"):
        replace("fixed_evaluation_metrics.py", "g1-official-stair-material-v2-fixed-evaluation-" + suffix,
                namespace + "-fixed-evaluation-" + suffix)
    service["fixed_evaluation_metrics.py"] = fixed_phase_cadence(service["fixed_evaluation_metrics.py"])
    # The score protocol remains identical to the original nominal benchmark.
    replace("curriculum_evidence_watch.py", 'if spec["mode"] == "random-speed-entry-v4":',
            'if spec["mode"] in ("random-speed-entry-v4", "random-speed-entry-v5"):')
    replace("curriculum_evidence_watch.py", "if material_phase:\n",
            'successor = manifest.get("command_successor")\n        if successor:\n'
            '            _require(material_phase == session.get("material_phase"), "Mismatched checkpoint safety phase")\n'
            '            _require(mode == successor["training_mode"] and (phase == successor.get("inherited_curriculum")\n'
            '                     or (phase["parent_update"] == successor["parent_update"] and phase["parent_sha256"] == successor["parent_sha256"])), "Mismatched successor phase")\n'
            '            parent, digest = successor["parent_update"], _sha(successor["parent_sha256"])\n'
            '        elif material_phase:\n')
    replace("curriculum_evidence_watch.py", 'mode, parent, digest = phase["mode"]',
            'from simulation.isaaclab.stair_command_successor import active_diagnostic_phase\n'
            '        phase = active_diagnostic_phase(training, manifest, session, phase)\n'
            '        mode, parent, digest = phase["mode"]')
    replace("curriculum_evidence_watch.py", 'expected = sorted({parent, parent+1,',
            'extra = manifest.get("command_successor", {}).get("additional_evaluations", ())\n'
            '        expected = sorted({parent, parent+1, *extra,')
    replace("publish_checkpoint.py", "or (state['ppo_updates'] == fork_update + 1",
            "or (state['ppo_updates'] in fork_extras and previous['ppo_updates'] < state['ppo_updates'])\n"
            "                        or (state['ppo_updates'] == fork_update + 1")
    replace("publish_checkpoint.py", "if previous and sequence <",
            "fork_extras = json.loads((training / 'manifest.json').read_text())['command_successor'].get('additional_evaluations', [])\n"
            "    if previous and sequence <")
    if bounded:
        replace("health_watch.py", "elif session.get('status') == 'completed':",
                "elif session.get('status') == 'comparison_budget_reached':\n"
                "        state['status'] = 'comparison_budget_reached'\n"
                "    elif session.get('status') == 'completed':")
    for name, code in service.items():
        compile(code, name, "exec")
    return service


def active_diagnostic_phase(training, manifest, session, recorded):
    """An exact fork may still expose the inherited curriculum while validating the first frozen panel."""
    successor = manifest.get("command_successor")
    if successor and recorded == successor.get("inherited_curriculum"):
        if read(training / "training-command-curriculum.json") != recorded:
            raise ValueError("Inherited evaluation curriculum differs from the signed fork")
        return recorded
    if (not successor or session["status"] != "resuming" or session["ppo_updates"] != successor["parent_update"]
            or recorded["mode"] != successor["previous_mode"]):
        return recorded
    activation = read(training / "training-command-curriculum.json")
    expected = dict(schema=1, previous=recorded, mode=successor["training_mode"],
                    parent_update=successor["parent_update"], parent_sha256=successor["parent_sha256"])
    if activation != expected or session["checkpoint_sequence"] != successor["parent_sequence"]:
        raise ValueError("Inconsistent preparation boundary for the frozen diagnostic")
    return activation


def signature(root, private):
    args = ["openssl", "pkeyutl", "-rawin", "-in", str(root / RECORD)]
    if private:
        subprocess.run(["openssl", "pkey", "-in", str(private), "-pubout", "-out",
                        str(root / "attestation-ed25519.pub")], check=True)
        subprocess.run([*args, "-sign", "-inkey", str(private), "-out", str(root / "attestation.sig")], check=True)
    subprocess.run([*args, "-verify", "-pubin", "-inkey", str(root / "attestation-ed25519.pub"),
                    "-sigfile", str(root / "attestation.sig")], check=True, stdout=subprocess.DEVNULL)


def verify(root):
    signature(root, None)
    payload = read(root / RECORD)
    for rel, expected in payload["sealed_files_sha256"].items():
        if sha(root / rel) != expected:
            raise ValueError(f"Successor seal mismatch: {rel}")
    return payload


def install_fixed_metrics_supplement(root):
    """Keep installed/signed services byte-identical; replay off-cadence primaries in their own ledger."""
    verify(root)
    original = root / "fixed_evaluation_metrics.py"
    source = fixed_phase_cadence(original.read_text())
    substitutions = {
        "RUN = Path(__file__).resolve().parent": "RUN = Path(__file__).resolve().parents[1]",
        "OUT = RUN / 'fixed-evaluation-metrics'": "OUT = RUN / 'fixed-evaluation-round1'",
        "PUBLIC = Path('/mnt/data')": "PUBLIC = OUT / 'tables'",
        "RUN/'.fixed-evaluation-metrics.lock'": "RUN/'.fixed-evaluation-round1.lock'",
    }
    for old, new in substitutions.items():
        if source.count(old) != 1:
            raise ValueError("Unsupported nominal ledger paths")
        source = source.replace(old, new)
    compile(source, str(original), "exec")
    folder = root / "fixed-evaluation-round1"
    folder.mkdir(exist_ok=True)
    script = folder / "fixed_evaluation_metrics.py"
    if script.exists() and script.read_text() != source:
        raise ValueError("A different supplemental scorer is already installed")
    if not script.exists():
        with script.open("x") as output:
            output.write(source)
    proof = folder / "source-proof.json"
    if not proof.exists():
        save(proof, dict(original_service_sha256=sha(original), supplemental_service_sha256=sha(script),
                         signed_deployment_sha256=sha(root / RECORD), original_ledger=str(root / "fixed-evaluation-metrics"),
                         source="Signed nominal implementation with fork cadence, separate output and lock paths."))
    if read(proof)["supplemental_service_sha256"] != sha(script):
        raise ValueError("Supplemental nominal scorer differs from its receipt")
    return script


def prepare(parent, pin, drive, destination, model, port, *, preflight=False):
    import torch
    from simulation.isaaclab import stair_official
    from simulation.isaaclab.stair_course import GAIT_RULE_ID
    from simulation.isaaclab.stair_ppo_optimizer import MODE, PREVIOUS_SPLIT_MODE, adaptive_settings
    from simulation.isaaclab.stair_resume_contract import compatible_resume_course
    from simulation.isaaclab.stair_random_command import ORDINAL_ENTRY, REACQUIRE_ENTRY, WAYPOINT_HORIZONS_S
    from simulation.isaaclab.stair_slip import LEGACY_SAFE_GAIT_RULE_ID, MATERIAL_GAIT_RULE_ID
    from simulation.isaaclab.stair_round2_launch import ANKLE, PARENT_SHA256, ROUND2, training_environment, training_factors

    parent, pin, drive, destination, model = (p.resolve() for p in (parent, pin, drive, destination, model))
    run_name = destination.name
    round2 = run_name in (ROUND2, ANKLE)
    source_name = RUN if round2 else SOURCE
    env = training_environment(run_name)
    if (parent.name != source_name or run_name not in (RUN, ROUND2, ANKLE) or parent.parent != destination.parent
            or destination.exists() or GAIT_RULE_ID != MATERIAL_GAIT_RULE_ID):
        raise ValueError("Expected separate, fresh official material successor")
    original = parent / "training"
    previous_manifest = read(original / "manifest.json")
    state = read(original / "session.json")
    if not round2 and (state["status"] in ("interrupted", "completed") or (parent / "health.stop").exists()):
        raise ValueError("Parent is intentionally inactive")
    if round2:
        verify(parent)
    if previous_manifest["official_initialization"] != stair_official.provenance(model, GAIT_RULE_ID):
        raise ValueError("Missing official Stair initialization")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if not preflight:
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "simulation"], cwd=ROOT, check=True)
    raw = read(drive)
    expected = sha(pin)
    if (drive.parent != parent / "drive-verified" or raw["experiment"] != source_name or raw["shared"] is not False
            or not raw["drive_file_id"] or not raw["sha256_verified_utc"] or
            raw["sha256"] != expected or raw["remote_sha256"] != expected or
            raw["remote_bytes"] != raw["bytes"] or raw["bytes"] != pin.stat().st_size):
        raise ValueError("Verified parent Drive receipt disagrees with exact checkpoint")
    if round2 and (expected != PARENT_SHA256 or raw["ppo_updates"] != 320
                   or raw.get("parent_ids") != ["1hHCY_NFvawBSroW83tghn1i3vfk2iK7v"]
                   or [(entry["type"],entry["role"]) for entry in raw.get("permissions", [])] != [("user","owner")]):
        raise ValueError("Round 2 requires the private, verified, precisely specified PPO 320 checkpoint")
    previous_optimizer = MODE if round2 else PREVIOUS_SPLIT_MODE
    optimizer_mode = MODE
    settings = adaptive_settings()
    if round2:
        from simulation.isaaclab.stair_ppo_optimizer import SYMMETRY_MODE
        from simulation.isaaclab.stair_symmetry import mirror_settings
        optimizer_mode = SYMMETRY_MODE
        symmetry = env["G1_STAIR_SYMMETRY_PROFILE"]
        settings = dict(adaptive_settings(optimizer_mode), symmetry_profile=symmetry,
                        symmetry_loss=mirror_settings(symmetry))
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".round1-prepare-") as scratch:
        temp = Path(scratch)
        root = temp / "successor"
        out = root / "training"
        rolling = out / "rolling"
        rolling.mkdir(parents=True)
        metadata = root / "optimizer-migration-v2"
        metadata.mkdir()
        immutable = metadata / f"checkpoint-{raw['checkpoint_sequence']}.pt"
        shutil.copyfile(pin, immutable)
        if sha(immutable) != expected:
            raise ValueError("Fork source changed while copying")
        payload = torch.load(immutable, map_location="cpu", weights_only=True)
        p = payload["progress"]
        n, seq = p["ppo_updates"], p["checkpoint_sequence"]
        if (p["status"] in ("interrupted", "completed") or raw["ppo_updates"] != n or raw["checkpoint_sequence"] != seq
                or p["gait_rule_id"] != MATERIAL_GAIT_RULE_ID or p["material_phase"] != previous_manifest["material_phase"]
                or p["initialization_mode"] != previous_manifest["official_initialization"]["mode"]
                or p["physical_envs"] != 75 or p["nominal_eval_envs"] != 75
                or p["optimizer_schedule"] != previous_optimizer
                or payload["optimizer"]["param_groups"][0].get("schedule") != previous_optimizer
                or [g.get("role") for g in payload["optimizer"]["param_groups"]] != ["actor_encoder", "critic", "log_std"]):
            raise ValueError("Parent checkpoint is not the expected adaptive material state")
        os.link(immutable, rolling / f"checkpoint-{seq % 2}.pt")
        shutil.copyfile(drive, metadata / "parent-drive.json")
        prior = read(original / "training-command-curriculum.json")
        previous_mode = REACQUIRE_ENTRY if round2 else ORDINAL_ENTRY
        if prior["mode"] != previous_mode or p["training_command_curriculum"] != prior:
            raise ValueError("Expected supported training curriculum on the verified checkpoint")
        proposal = prior if round2 else dict(schema=1, previous=prior, mode=REACQUIRE_ENTRY, parent_update=n, parent_sha256=expected)
        save(out / "training-command-curriculum.json", proposal)
        for name in ("training-approach.json", "training-heading-reward.json", "material-parent.pt",
                     "material-provenance.json", MATERIAL_GAIT_RULE_ID + ".json", "verification/plan.json"):
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original / name, out / name)
        if run_name == ANKLE:
            from simulation.isaaclab.stair_ankle_fork_record import COURSE, child_gait_record
            gait_file = out / (MATERIAL_GAIT_RULE_ID + ".json")
            child_record = child_gait_record(read(gait_file), run=run_name, environment=env,
                                            parent_sha=expected, course_source_sha=sha(ROOT / COURSE))
            gait_file.unlink()  # A staged copy inside the fresh fork.
            save(gait_file, child_record)
        if (read(out / "training-heading-reward.json") != p["training_heading_reward"]
                or sha(out / "material-parent.pt") != previous_manifest["material_bootstrap_sha256"]):
            raise ValueError("Original material or heading lineage differs")
        shutil.copytree(original / "initialization-evidence", out / "initialization-evidence")
        for update in (0, 1):
            stair_official.verify_prior_boundary(out / "initialization-evidence", update, 75, expected_gait=LEGACY_SAFE_GAIT_RULE_ID)
        phase = dict(parent_sha256=expected, parent_update=n, parent_sequence=seq, training_mode=REACQUIRE_ENTRY,
                     previous_mode=previous_mode, training_and_diagnostic_horizons_s=WAYPOINT_HORIZONS_S,
                     nominal_protocol="operator-clock-v1", nominal_horizons_s={"up": 12., "down": 12., "continuous": 24.},
                     parent_optimizer=previous_optimizer, optimizer=optimizer_mode, historical_optimizer_parent=p["optimizer_parent_sha256"])
        if round2:
            phase.update(training_environment=env, inherited_curriculum=prior, additional_evaluations=[n + 3],
                         parent_attestation_sha256=sha(parent / RECORD))
        config = dict(schema=1, run=run_name, worktree=str(ROOT), commit=commit, model=str(model), live_port=port,
                      parent_sequence=seq, parent_update=n, parent_sha256=expected, gait_rule_id=MATERIAL_GAIT_RULE_ID,
                      parent_drive_receipt=str(drive), successor_seal=RECORD)
        if round2:
            config["training_environment"] = env
        if run_name == ANKLE:
            config["comparison_stop_update"] = n + 3
        save(root / "adaptive-ppo-launch.json", config)
        argv = list(previous_manifest["argv"])
        argv[argv.index("--output") + 1] = str(destination / "training")
        for key, value in (("--live-port", str(port)), ("--optimizer-parent-sha256", expected)):
            if key in argv:
                argv[argv.index(key) + 1] = value
            else:
                argv.extend((key, value))
        if "--adaptive-official-ppo" not in argv:
            argv.append("--adaptive-official-ppo")
        if run_name == ANKLE:
            argv.extend(("--comparison-stop-update", str(n + 3)))
        stamp = datetime.now(timezone.utc).isoformat()
        coursesrc = "simulation/isaaclab/stair_course.py"
        if not compatible_resume_course(previous_manifest["source_sha256"][coursesrc], sha(ROOT / coursesrc), GAIT_RULE_ID):
            raise ValueError("Strict reward/course source migration has not been verified")
        sources = [*ROOT.glob("simulation/isaaclab/stair_*.py"), *ROOT.glob("simulation/policy/training_prep/*.py")]
        manifest = dict(previous_manifest, argv=argv, source_commit=commit, started_utc=stamp,
                        source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sources},
                        live_url=f"http://{IPv4Address(socket.INADDR_LOOPBACK)}:{port}", command_successor=phase,
                        hyperparameters=dict(previous_manifest["hyperparameters"],optimizer_schedule=optimizer_mode,**settings))
        if round2:
            factors = training_factors(env)
            manifest.update(signal_factors=factors, continual=dict(previous_manifest["continual"], signal_factors=factors,
                            domain_randomization=env["G1_STAIR_DOMAIN_PROFILE"]))
        save(out / "manifest.json", manifest)
        save(out / "session.json", dict(p, status="prepared", training_command_curriculum=proposal))
        templates = parent.parent / SOURCE
        files = service_sources(templates, ROOT, namespace=run_name.removeprefix("isaac-"), bounded=run_name == ANKLE)
        for name, content in files.items():
            (root / name).write_text(content)
        # The fork checkpoint is byte-identical, including actor, encoder, critic, Adam and RNG.
        static = [root / "adaptive-ppo-launch.json", root / "training/manifest.json", immutable,
                  metadata / "parent-drive.json", *(root / name for name in files),
                  *(out / name for name in ("training-command-curriculum.json", "training-heading-reward.json", "training-approach.json"))]
        if run_name == ANKLE:
            static.append(out / (MATERIAL_GAIT_RULE_ID + ".json"))
        save(root / RECORD, dict(schema=1, run=run_name, parent_run=source_name, phase=phase, source_commit=commit,
             signed_utc=stamp, original_manifest_sha256=sha(original / "manifest.json"), startup=argv,
             service_template_run=templates.name, parent_services_sha256={name:sha(templates / name) for name in files},
             signer="per-deployment ephemeral Ed25519",
             sealed_files_sha256={str(f.relative_to(root)):sha(f) for f in static}))
        key = temp / "private.pem"
        subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(key)], check=True)
        signature(root, key)
        verify(root)
        attestation_sha = sha(root / RECORD)
        if not preflight:
            root.rename(destination)
    return dict(run=run_name, update=n, sha256=expected, commit=commit, attestation_sha256=attestation_sha,
                preflight_only=preflight)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("verify")
    check.add_argument("root", type=Path)
    ledger = actions.add_parser("install-fixed-supplement")
    ledger.add_argument("root", type=Path)
    prep = actions.add_parser("prepare")
    for flag in ("parent", "pin", "drive", "destination", "model"):
        prep.add_argument("--" + flag, type=Path, required=True)
    prep.add_argument("--port", type=int, default=8774)
    prep.add_argument("--preflight", action="store_true", help="Verify the full fork in a temporary staging area")
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.root)
    elif args.action == "install-fixed-supplement":
        print(install_fixed_metrics_supplement(args.root))
    else:
        print(json.dumps(prepare(args.parent, args.pin, args.drive, args.destination, args.model, args.port,
                                 preflight=args.preflight), indent=2))
