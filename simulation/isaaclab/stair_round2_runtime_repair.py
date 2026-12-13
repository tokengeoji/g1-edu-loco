"""Chain a signed Round 2 reset-verification repair to the unchanged, privately backed training checkpoint."""
import argparse
from datetime import datetime, timezone
import fcntl
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile

from simulation.isaaclab.stair_command_successor import RECORD, read, save, sha, signature, verify
from simulation.isaaclab.stair_round2_launch import ANKLE, PARENT_SHA256, ROUND2


PREVIOUS = "89ea2b27fc8263ffcf5ecdd814d31bad57a35bcc"
PRINCIPAL_CHECKPOINT = "ea506e709d1ad968047dbf88585fe5c5dac876c3aabf28deb17b12a64a27c395"
FILES = ("adaptive-ppo-launch.json", "attestation-ed25519.pub", "attestation.sig", RECORD)
REPAIR = "round2-reset-resolution-repair"
GENERAL_REPAIR = "round2-native-reset-verification-repair"
FOLDER = "1hHCY_NFvawBSroW83tghn1i3vfk2iK7v"
HERE = Path(__file__).resolve().parents[2]
REPAIR_FILES = {
    "simulation/isaaclab/" + name for name in (
        "stair_reset_readback.py", "stair_vector_env.py", "stair_vector_collect.py",
        "stair_round2_runtime_repair.py", "test_stair_reset_readback.py", "test_stair_round2_runtime_repair.py")
}


def boundary(run, state, receipt, checkpoint, *, expected=None):
    explicit = expected is not None
    reason = GENERAL_REPAIR if explicit else REPAIR
    if explicit and (run.name != ROUND2 or type(expected[0]) is not int or expected[0] < 321
                     or not re.fullmatch("[a-f0-9]{64}", expected[1])):
        raise ValueError("Expected a named principal checkpoint for subsequent maintenance")
    if not explicit:
        expected = {ROUND2:(321, PRINCIPAL_CHECKPOINT), ANKLE:(320, PARENT_SHA256)}[run.name]
    if (state.get("checkpoint_sequence"), state.get("ppo_updates")) != (expected[0], expected[0]):
        raise ValueError("Unexpected runtime repair checkpoint")
    if run.name == ROUND2:
        marker = run / "health.stop"
        if (state.get("status") != "failed" or "verification reset delta" not in state.get("error", "")
                or not marker.is_file() or read(marker).get("reason") != reason):
            raise ValueError("The failed principal is not held at its reset-verification error")
    elif state.get("status") != "prepared" or (run / "health.stop").exists() or (run / "trainer.pid").exists():
        raise ValueError("Expected the unstarted sidecar")
    data = read(receipt)
    if explicit and (data.get("experiment") != run.name or data.get("checkpoint_sequence") != expected[0]
                     or not data.get("drive_file_id") or not data.get("sha256_verified_utc")):
        raise ValueError("Expected this principal's own verified Drive file")
    checkpoint_hash = sha(checkpoint)
    if (checkpoint_hash != expected[1] or data.get("sha256") != checkpoint_hash
            or data.get("remote_sha256") != checkpoint_hash or data.get("ppo_updates") != expected[0]
            or data.get("bytes") != checkpoint.stat().st_size or data.get("remote_bytes") != data["bytes"]
            or data.get("shared") is not False or data.get("parent_ids") != [FOLDER]
            or [(v["type"], v["role"]) for v in data.get("permissions", [])] != [("user","owner")]):
        raise ValueError("Repair needs the exact verified checkpoint and private remote receipt")
    return expected


def archive_signature(source, target):
    if not target.is_dir():
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "published"
            stage.mkdir()
            for name in FILES:
                shutil.copyfile(source / name, stage / name)
            signature(stage, None)
            stage.rename(target)
    signature(target, None)


def install(run, checkpoint, receipt, *, previous_commit=None, expected=None):
    if (previous_commit is None) != (expected is None):
        raise ValueError("Provide the previous signed commit and exact checkpoint together")
    prior_commit = previous_commit or PREVIOUS
    if not re.fullmatch("[a-f0-9]{40}", prior_commit):
        raise ValueError("Expected a full prior commit")
    config_name = FILES[0]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "simulation"], cwd=HERE, check=True)
    if commit == prior_commit:
        raise ValueError("Expected the immutable corrected training checkout")
    subprocess.run(["git", "merge-base", "--is-ancestor", prior_commit, commit], cwd=HERE, check=True)
    changed = subprocess.check_output(["git", "diff", "--name-only", prior_commit, commit, "--", "simulation"],
                                      cwd=HERE, text=True).splitlines()
    permitted_files = set(REPAIR_FILES)
    if expected is not None:
        # Prior docs/metadata-only ankle fork repair tooling has no execution path in the main policy.
        permitted_files.update("simulation/isaaclab/" + f for f in (
            "stair_ankle_fork_record.py", "test_stair_ankle_fork_record.py", "stair_command_successor.py"))
    if set(changed) - permitted_files:
        raise ValueError("Runtime repair contains changes outside the signed reset correction")
    root = run / "runtime-revisions"
    root.mkdir(exist_ok=True)
    previous = root / prior_commit
    current = root / commit
    with (run / ".supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read(run / "training/session.json")
        update, digest = boundary(run, state, receipt, checkpoint, expected=expected)
        if not current.exists():
            original = verify(run)
            if original["source_commit"] != prior_commit:
                raise ValueError("Expected original signed deployment")
            archive_signature(run, previous)
            if sha(run / RECORD) != sha(previous / RECORD):
                raise ValueError("Archived signed revision differs from live source")
        signature(previous, None)
        old = read(previous / RECORD)
        if old["source_commit"] != prior_commit or read(previous / config_name)["commit"] != prior_commit:
            raise ValueError("Previous signed runtime differs")
        if not current.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / "published"
                stage.mkdir()
                pin = stage / f"checkpoint-{update}.pt"
                pin.hardlink_to(checkpoint)
                if sha(pin) != digest:
                    raise ValueError("Active checkpoint changed while pinning")
                shutil.copyfile(receipt, stage / "private-drive.json")
                save(stage / "session-before.json", state)
                new_config = dict(read(previous / config_name), commit=commit, worktree=str(HERE))
                save(stage / config_name, new_config)
                sealed = old["sealed_files_sha256"].copy()
                sealed[config_name] = sha(stage / config_name)
                for name in FILES:
                    sealed[str((previous / name).relative_to(run))] = sha(previous / name)
                for name in (pin.name, "private-drive.json", "session-before.json"):
                    sealed[str((current / name).relative_to(run))] = sha(stage / name)
                migration = dict(reason=GENERAL_REPAIR if expected is not None else REPAIR, previous_commit=prior_commit, previous_worktree=read(previous/config_name)["worktree"],
                                 previous_attestation_sha256=sha(previous/RECORD), active_checkpoint_sha256=digest,
                                 active_ppo_update=update, changed_training_component="targeted lateral readback correction retaining original reset tolerance",
                                 corrected_source_files=changed,
                                 prior_checkpoint_policy_and_optimizer="unmodified")
                save(stage / RECORD, dict(old, source_commit=commit, runtime_repair=migration,
                                          signed_utc=datetime.now(timezone.utc).isoformat(), sealed_files_sha256=sealed))
                key = Path(tmp) / "key.pem"
                subprocess.run(["openssl","genpkey","-algorithm","Ed25519","-out",str(key)],check=True)
                signature(stage,key)
                stage.rename(current)
        signature(current, None)
        repair = read(current / RECORD)["runtime_repair"]
        if repair["active_checkpoint_sha256"] != digest or repair["active_ppo_update"] != update:
            raise ValueError("Different archived repair boundary")
        # A stopped writer or prepared sidecar permits an idempotent four-file swap. Retain both signed revisions.
        for name in FILES:
            old_hash, new_hash = sha(previous / name), sha(current / name)
            actual = sha(run / name)
            if actual not in (old_hash, new_hash):
                raise ValueError("Unexpected live administrative file " + name)
            if actual != new_hash:
                pending = run / (".runtime-repair-" + name)
                shutil.copyfile(current / name, pending)
                os.replace(pending, run / name)
        result = verify(run)
        if result["source_commit"] != commit:
            raise ValueError("Installed source differs")
        return result["runtime_repair"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("private_drive_receipt",type=Path)
    p.add_argument("--previous-commit",help="Signed source revision being repaired")
    p.add_argument("--expected-update",type=int)
    p.add_argument("--expected-sha256")
    args = p.parse_args()
    options=(args.previous_commit,args.expected_update,args.expected_sha256)
    if any(item is not None for item in options) and not all(item is not None for item in options):
        p.error("Subsequent maintenance requires all three explicit source and checkpoint arguments")
    expected = (args.expected_update,args.expected_sha256) if args.previous_commit else None
    print(install(args.run.resolve(strict=True), args.checkpoint.resolve(strict=True),
                  args.private_drive_receipt.resolve(strict=True),previous_commit=args.previous_commit,expected=expected))
