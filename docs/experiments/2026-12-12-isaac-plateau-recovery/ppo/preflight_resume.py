"""Read-only verification of the optimizer-only deployment patch and exact checkpoint for supervisor handover."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
RUN = Path("/workspace/runs/isaac-g1-official-stair-ft-v1")
LIVE = Path("/workspace/g1-official-finetune")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_source():
    record = json.loads((HERE / "optimizer-only-source.json").read_text())
    patch = HERE / "optimizer-only.patch"
    if digest(patch) != record["patch_sha256"]:
        raise ValueError("Optimizer-only patch changed after verification")
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LIVE, text=True).strip()
    if base != record["base"]:
        raise ValueError("Review the patch against the current primary source revision")
    subprocess.run(["git", "apply", "--check", str(patch)], cwd=LIVE, check=True)
    return record


def live_parent():
    import torch
    training = RUN / "training"
    session = json.loads((training / "session.json").read_text())
    if (RUN / "health.stop").exists() or session["status"] in ("completed", "interrupted", "failed"):
        raise ValueError("Preserve the stopped, failed or completed session for review")
    # The supervisor may record /isaac-sim/python.sh as its Popen child.
    # Bind any subsequent guard to the actual Python trainer process and start time.
    wrapper = int((RUN / "trainer.pid").read_text())
    candidates = [wrapper, *(int(pid) for pid in Path(f"/proc/{wrapper}/task/{wrapper}/children").read_text().split())]
    bound = []
    for pid in candidates:
        proc = Path("/proc") / str(pid)
        try:
            cmd = proc.joinpath("cmdline").read_bytes().decode().split("\0")
            if (proc.joinpath("cwd").resolve() == LIVE and proc.joinpath("exe").resolve().name.startswith("python")
                    and "simulation/isaaclab/stair_train.py" in cmd and "--resume" in cmd and "--output" in cmd
                    and cmd[cmd.index("--output") + 1] == str(training)):
                bound.append((pid, proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19]))
        except FileNotFoundError:
            pass
    if len(bound) != 1:
        raise ValueError("Could not bind one current Python trainer to the supervisor and run")
    pid, start_ticks = bound[0]
    proc = Path("/proc") / str(pid)
    seq = int(session["checkpoint_sequence"])
    checkpoint = training / "rolling" / f"checkpoint-{seq % 2}.pt"
    # Keep one descriptor open throughout the hash and deserialize operations.
    with checkpoint.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
        size = stream.seek(0, 2)
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    progress = state["progress"]
    if seq != progress["checkpoint_sequence"] or session["ppo_updates"] != progress["ppo_updates"]:
        raise ValueError("Durable head moved; inspect the next committed parent")
    receipt_path = RUN / "drive-verified" / f"{seq}-{sha}.json"
    receipt = json.loads(receipt_path.read_text())
    if (receipt["sha256"] != sha or receipt["remote_sha256"] != sha or receipt["shared"] is not False
            or receipt["bytes"] != size or receipt["remote_bytes"] != size or not receipt["drive_file_id"]
            or receipt.get("ppo_updates") != progress["ppo_updates"] or not receipt.get("sha256_verified_utc")):
        raise ValueError("Remote private checkpoint verification differs from the current durable parent")
    if (json.loads((training / "session.json").read_text())["checkpoint_sequence"] != seq
            or proc.joinpath("cwd").resolve() != LIVE
            or proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19] != start_ticks):
        raise ValueError("Trainer boundary changed while reading backup evidence")
    return dict(pid=pid, pid_start_ticks=start_ticks, checkpoint_sequence=seq, ppo_updates=progress["ppo_updates"], sha256=sha,
                backup_receipt=str(receipt_path), drive_file_id=receipt["drive_file_id"],
                append_on_guarded_resume=["--adaptive-official-ppo", "--optimizer-parent-sha256", sha])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-latest-parent", action="store_true")
    args = parser.parse_args()
    source = verify_source()
    evidence = dict(patch_sha256=source["patch_sha256"], candidate_tree=source["candidate_tree"])
    if args.verify_latest_parent:
        evidence["parent"] = live_parent()
    print(json.dumps(evidence, indent=2))
