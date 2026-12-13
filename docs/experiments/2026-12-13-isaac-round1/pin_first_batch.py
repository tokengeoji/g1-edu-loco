"""One-shot copy of the material round-one successor's first native PPO batch and checkpoint."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch

ROOT = Path("/workspace/runs/isaac-g1-official-stair-material-round1-v5")
PINS = Path("/workspace/runs/g1-round1-successor-preparation/paired-319")
PARENT = "c3fabb84693f43c9dfef2ed8afba4e9f9b74f64569e4a2618583bbeefc3e3e32"
TARGET = 319


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def pin(source, target, expected=None):
    if not target.is_file():
        with source.open("rb") as live, NamedTemporaryFile(dir=target.parent, delete=False) as private:
            name = Path(private.name)
            try:
                size = os.fstat(live.fileno()).st_size
                shutil.copyfileobj(live, private, length=1024*1024)
                private.flush()
                os.fsync(private.fileno())
                live.seek(0)
                checksum = file_digest(live, "sha256").hexdigest()
                if size != name.stat().st_size or checksum != digest(name) or expected and checksum != expected:
                    raise ValueError(f"Hash or size mismatch for {source}")
                os.link(name, target)
            finally:
                name.unlink(missing_ok=True)
    checksum = digest(target)
    if expected and checksum != expected:
        raise ValueError(f"Existing pin hash differs for {target}")
    return dict(source=str(source), pin=str(target), sha256=checksum, bytes=target.stat().st_size)


def capture(root, out):
    training = root / "training"
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    launch = json.loads((root/"adaptive-ppo-launch.json").read_bytes())
    assert launch["parent_sequence"] == 318 and launch["parent_sha256"] == PARENT
    parent = Path("/workspace/runs/g1-round1-successor-preparation/verified-parent-318.pt")
    saved = {"parent": pin(parent, out/"parent-318.pt", PARENT)}
    rolling = training/"rolling"
    final = out/"sources.json"
    if final.exists():
        registered = json.loads(final.read_bytes())
        for key in ("parent", "samples", "child", "receipt", "raw"):
            assert digest(Path(registered[key]["pin"])) == registered[key]["sha256"]
        return registered
    while True:
        samples = rolling/"samples.npz"
        existing = out/"samples-319.npz"
        if "samples" not in saved and (existing.exists() or samples.exists()):
            with np.load(existing if existing.exists() else samples, allow_pickle=False) as batch:
                index = int(batch["rollout_index"])
            if index > TARGET:
                raise RuntimeError("The rolling training samples have advanced past 319 before pinning")
            if index == TARGET:
                item = pin(samples, existing)
                with np.load(existing, allow_pickle=False) as batch:
                    assert int(batch["rollout_index"]) == TARGET
                saved["samples"] = item
        logfile = training/"progress.jsonl"
        rows = [json.loads(line) for line in logfile.read_text().splitlines() if line.endswith("}")]
        matches = [r for r in rows if r.get("event") == "ppo_update" and r["ppo_updates"] == TARGET]
        if matches and "samples" in saved:
            result, = matches
            archive = result["episode_archive"]
            receipt = training/"partial-traces"/archive["receipt_path"]
            identity = json.loads(receipt.read_bytes())
            assert identity["checkpoint_sha256"] == archive["checkpoint_sha256"] == PARENT
            assert len(identity["lanes"]) == 75 and identity["policy_mode"] == "ppo_sample"
            saved["receipt"] = pin(receipt, out/"receipt.json", archive["receipt_sha256"])
            saved["raw"] = pin(receipt.parent/identity["dataset"]["path"], out/"episodes.npz", archive["dataset_sha256"])
            child_file = rolling/f"checkpoint-{result['checkpoint_sequence'] % 2}.pt"
            child = torch.load(child_file, map_location="cpu", weights_only=True)
            assert child["progress"]["ppo_updates"] == TARGET and child["progress"]["checkpoint_sequence"] == result["checkpoint_sequence"]
            assert child["progress"]["optimizer_parent_sha256"] == PARENT
            saved["child"] = pin(child_file, out/"child-319.pt")
            child = torch.load(out/"child-319.pt", map_location="cpu", weights_only=True)
            assert child["progress"]["optimizer_last_update"] == {k: result[k] for k in child["progress"]["optimizer_last_update"]}
            saved["native_progress"] = result
            final.write_text(json.dumps(saved, indent=2, allow_nan=False) + "\n")
            return saved
        session = json.loads((training/"session.json").read_bytes())
        if session["status"] in {"paused", "stopped", "completed"}:
            raise RuntimeError(f"Successor reports {session['status']} before the first accepted PPO batch")
        time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=PINS)
    args = parser.parse_args()
    os.umask(0o077)
    s = capture(args.run, args.out)
    print({key: s[key]["sha256"] for key in ("samples", "parent", "child", "receipt", "raw")})
