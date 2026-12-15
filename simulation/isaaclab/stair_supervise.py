"""Supervise an existing official run after a checkpoint-bound optimizer migration."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_text())


def optimizer_origin(phase, checkpoint_sha):
    """A same-schedule fork inherits the migration already recorded by the saved Adam state."""
    if not phase or phase["parent_optimizer"] != phase["optimizer"]:
        return checkpoint_sha
    origin = phase["historical_optimizer_parent"]
    if phase["parent_sha256"] != checkpoint_sha or not re.fullmatch(r"[a-f0-9]{64}", origin):
        raise ValueError("Invalid optimizer lineage on the signed checkpoint fork")
    return origin


def launch(root):
    config = read(root / "adaptive-ppo-launch.json")
    output = root / "training"
    work = Path(config["worktree"]).resolve(strict=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=work, text=True).strip()
    if config["run"] != root.name or not re.fullmatch(r"[a-f0-9]{40}", commit) or commit != config["commit"]:
        raise ValueError("Optimizer launch state points to a different run or revision")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "simulation"], cwd=work, check=True)
    manifest = read(output / "manifest.json")
    if not manifest.get("official_initialization") or manifest["gait_rule_id"] != config["gait_rule_id"]:
        raise ValueError("Supervisor requires this run's original official policy and gait rule")
    parent = root / "optimizer-migration-v2" / f"checkpoint-{config['parent_sequence']}.pt"
    with parent.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != config["parent_sha256"]:
        raise ValueError("Optimizer migration parent checksum differs")
    width_file = root / "parallel-scale" / "training-width.json"
    width = read(width_file)["physical_envs"] if width_file.is_file() else manifest["continual"]["num_envs"]
    if type(width) is not int or width < 75:
        raise ValueError("Invalid training width")
    material = bool(manifest.get("material_phase"))
    inherited = os.environ
    if "command_successor" in manifest or config.get("successor_seal"):
        if not manifest.get("command_successor") or config.get("successor_seal") != "successor-attestation.json":
            raise ValueError("Incomplete command successor launch contract")
        subprocess.run([sys.executable, str(work / "simulation/isaaclab/stair_command_successor.py"),
                        "verify", str(root)], check=True)
        inherited = {name: value for name, value in os.environ.items() if not name.startswith("G1_STAIR_")}
    env = dict(inherited, G1_STAIR_SAFE_FINISH="1", G1_STAIR_COMMAND_PROTOCOL="operator-clock-v1",
               G1_STAIR_LANE_LAYOUT="legacy", G1_STAIR_MATERIAL_PHASE=str(int(material)),
               G1_STAIR_SLIP_ESTIMATOR="material-displacement-v2" if material else "prior-twist-v1")
    settings = config.get("training_environment", {})
    if settings != manifest.get("command_successor", {}).get("training_environment", {}):
        raise ValueError("Signed training environment and launch configuration disagree")
    protected = set(env) - set(inherited)
    if any(key in protected or not key.startswith("G1_STAIR_") or not isinstance(value, str)
           for key, value in settings.items()):
        raise ValueError("Unsupported successor environment override")
    env.update(settings)
    args = ["/isaac-sim/python.sh", "-u", "simulation/isaaclab/stair_train.py", "--headless",
            "--enable_cameras", "--device", "cuda:0", "--until-complete", "--eval-every",
            str(manifest["continual"]["eval_every"]), "--vary-training-approach", "--interleave-partial-checks",
            "--live-port", str(config["live_port"]), "--model", config["model"], "--seed",
            str(manifest["continual"]["seed"]), "--output", str(output), "--num-envs", str(width),
            "--resume", "--adaptive-official-ppo", "--optimizer-parent-sha256",
            optimizer_origin(manifest.get("command_successor"), digest)]
    if width_file.is_file():
        args.append("--resize-on-resume")
    if "comparison_stop_update" in config:
        budget = config["comparison_stop_update"]
        if type(budget) is not int or budget <= config["parent_update"]:
            raise ValueError("Invalid fixed comparison budget")
        args.extend(("--comparison-stop-update", str(budget)))
    return work, args, env


def supervise(root, handoff):
    output = root / "training"
    with (root / ".supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (root / "supervisor.pid").write_text(f"{os.getpid()}\n")
        delay, last_sequence = 20, None
        while True:
            session = read(output / "session.json")
            if (root / "health.stop").exists() or session["status"] in ("completed", "comparison_budget_reached"):
                return
            if session["status"] == "interrupted":
                # A deliberate migration may consume one recorded interruption.
                # A subsequent user interrupt at the same sequence must still stop.
                permit = root / "optimizer-migration-v2" / "handoff-once.json"
                if not handoff or not permit.is_file():
                    return
                approved = read(permit)
                if (approved["sequence"] != session["checkpoint_sequence"]
                        or approved["sha256"] != read(root / "adaptive-ppo-launch.json")["parent_sha256"]):
                    raise ValueError("Handoff interruption differs from pinned checkpoint")
                permit.rename(permit.with_name("handoff-consumed.json"))
            handoff = False
            work, args, env = launch(root)
            print(json.dumps(dict(event="supervised_resume", work=str(work), args=args)), flush=True)
            with subprocess.Popen(args, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
                (root / "trainer.pid").write_text(f"{child.pid}\n")
                log = root / "trainer.log"
                with log.open("ab", buffering=0) as stream:
                    for line in child.stdout:
                        stream.write(line)
                        if stream.tell() > 4 * 1024 * 1024:
                            log.replace(root / "trainer.previous.log")
                            with log.open("ab") as fresh:
                                os.dup2(fresh.fileno(), stream.fileno())
                rc = child.wait()
            session = read(output / "session.json")
            if session["status"] in {"completed", "interrupted", "comparison_budget_reached"} or (root / "health.stop").exists():
                return
            sequence = session["checkpoint_sequence"]
            if sequence != last_sequence:
                delay = 20
            print(f"trainer exited rc={rc} status={session['status']} checkpoint={sequence}, retry in {delay}s", flush=True)
            time.sleep(delay)
            last_sequence, delay = sequence, min(300, 2 * delay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--handoff", action="store_true")
    args = parser.parse_args()
    supervise(args.run.resolve(strict=True), args.handoff)
