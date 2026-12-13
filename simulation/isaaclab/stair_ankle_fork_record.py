"""Bind a new, opted-in ankle reward experiment to its integrated source at the verified fork."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from simulation.isaaclab.stair_command_successor import RECORD, read, save, sha, signature, verify
from simulation.isaaclab.stair_round2_launch import ANKLE, PARENT_SHA256, training_environment


GAIT = "impact-free-balanced-route-slip-material-v4"
COURSE = "simulation/isaaclab/stair_course.py"
PREVIOUS = "7af13ccceead66c0e1a71aa41fdccdf031dacc47143127b1bbe3c750ade5fd08"
INTEGRATED = "e4ad69663db4a39cc0d9773fd2a3b35017f19f29b828a69e0a3060450ef169af"
SLIP = "235752ad03298b346721fd518788422ef330d8ab8f693e9e8cdb2c241a0fa6e6"
CONTACT = "6b66161939cad7721e22e9d669b1c2c0b05eca321778cd4bc860efa6bc8cc504"
WHY = "round2-ankle-inherited-gait-record"
FAILURE = "ValueError: The current gait rule differs from this continual run's committed rule"


def child_gait_record(parent, *, run, environment, parent_sha, course_source_sha):
    wanted = dict(gait_rule_id=GAIT, course_source=COURSE, course_sha256=PREVIOUS,
                  slip_source_sha256=SLIP, slip_rule_id="per-foot-loaded-slip-500hz-material-displacement-v2",
                  contact_motion_sha256=CONTACT)
    if (run != ANKLE or environment != training_environment(ANKLE) or parent_sha != PARENT_SHA256
            or course_source_sha != INTEGRATED or parent != wanted):
        raise ValueError("Unexpected ankle fork source, checkpoint, strict contact, slip, or gait metadata")
    return dict(parent, course_sha256=course_source_sha)


def repair_initial_marker(root):
    """Migrate an unstarted deployed fork after a failed native initialization. Preserve its signed provenance."""
    proof = verify(root)
    training = root / "training"
    config = read(root / "adaptive-ppo-launch.json")
    manifest = read(training / "manifest.json")
    work = Path(config["worktree"])
    expected_stop = root / "health.stop"
    if (not expected_stop.exists() or read(expected_stop).get("reason") != WHY
            or proof.get("runtime_repair",{}).get("active_checkpoint_sha256") != PARENT_SHA256
            or read(training/"session.json").get("error") != FAILURE or (training/"progress.jsonl").exists()):
        raise ValueError("Expected a disarmed pre-initialization failure on the verified 320 sidecar")
    rolling, = (training/"rolling").glob("checkpoint-*.pt")
    if (sha(rolling) != PARENT_SHA256 or sha(work/COURSE) != manifest["source_sha256"][COURSE]
            or sha(work/"simulation/isaaclab/stair_slip.py") != SLIP
            or sha(work/"simulation/isaaclab/stair_contact_motion.py") != CONTACT):
        raise ValueError("The initial checkpoint or strict physics contract differs")
    marker = training / (GAIT+".json")
    destination = root / WHY
    with (root/".supervisor.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not destination.exists():
            with tempfile.TemporaryDirectory(dir=root) as temp:
                stage=Path(temp)/"published";stage.mkdir()
                parent=read(marker)
                child=child_gait_record(parent,run=root.name,environment=config["training_environment"],
                                        parent_sha=config["parent_sha256"],course_source_sha=sha(work/COURSE))
                shutil.copyfile(marker,stage/"original.json")
                shutil.copyfile(training/"session.json",stage/"original-failure.json")
                save(stage/"child.json",child)
                source=Path(__file__).resolve()
                payload=dict(reason=WHY, run=root.name, prior_attestation_sha256=sha(root/RECORD),
                             training_commit=config["commit"], parent_sha256=PARENT_SHA256,
                             tool_sha256=sha(source), original_gait_sha256=sha(stage/"original.json"),
                             child_gait_sha256=sha(stage/"child.json"), failure_sha256=sha(stage/"original-failure.json"))
                save(stage/RECORD,payload)
                key=Path(temp)/"key.pem"
                subprocess.run(["openssl","genpkey","-algorithm","Ed25519","-out",str(key)],check=True)
                signature(stage,key)
                stage.rename(destination)
        signature(destination,None)
        document=read(destination/RECORD)
        if sha(marker) not in (document["original_gait_sha256"], document["child_gait_sha256"]):
            raise ValueError("Gait record changed during deployment")
        if (sha(root/RECORD) != document["prior_attestation_sha256"]
                or sha(destination/"child.json") != document["child_gait_sha256"]):
            raise ValueError("Gait repair attestation mismatch")
        replacement=marker.with_suffix(".next")
        shutil.copyfile(destination/"child.json",replacement)
        os.replace(replacement,marker)
        return document


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("run",type=Path)
    print(repair_initial_marker(ap.parse_args().run.resolve(strict=True)))
