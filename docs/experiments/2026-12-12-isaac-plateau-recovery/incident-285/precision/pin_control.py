"""Pin an existing material control checkpoint only after reading its original update."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch


def pin(source, destination, update):
    source = source.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as scratch:
        while True:
            existing = sorted(destination.glob(f"ppo-{update}-*.pt"))
            paths = existing or sorted((source / "rolling").glob("checkpoint-*.pt"))
            for path in paths:
                candidate = Path(scratch) / "candidate.pt"
                try:
                    os.link(path, candidate)
                except FileNotFoundError:
                    continue
                try:
                    data = torch.load(candidate, map_location="cpu", weights_only=True)
                    progress = data["progress"]
                    if progress["ppo_updates"] != update:
                        continue
                    rule = "impact-free-balanced-route-slip-material-v4"
                    if (
                        progress["gait_rule_id"] != rule
                        or progress["initialization_mode"] != "author-stair-onnx-finetune-v1"
                    ):
                        raise ValueError("Unexpected checkpoint lineage or guard")
                    with candidate.open("rb") as f:
                        digest = file_digest(f, "sha256").hexdigest()
                    target = destination / f"ppo-{update}-{digest}.pt"
                    if target.exists():
                        if not os.path.samefile(candidate, target):
                            raise ValueError("Unexpected checkpoint name collision")
                    else:
                        os.link(candidate, target)
                    proof = destination / f"pinned-{update}.json"
                    if not proof.exists():
                        item = dict(
                            source_training=str(source),
                            checkpoint=str(target),
                            sha256=digest,
                            bytes=target.stat().st_size,
                            source_inode=path.stat().st_ino
                            if path.exists() and os.path.samefile(candidate, path)
                            else None,
                            target_inode=target.stat().st_ino,
                            progress=progress,
                        )
                        with proof.open("x") as out:
                            json.dump(item, out, indent=2)
                            out.write("\n")
                    print("PINNED", update, digest, flush=True)
                    return
                finally:
                    candidate.unlink(missing_ok=True)
            current = json.loads((source / "session.json").read_bytes())
            if current["ppo_updates"] > update + 1 and not existing:
                raise RuntimeError("Requested immutable rolling version is no longer present")
            time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("updates", nargs="+", type=int)
    args = parser.parse_args()
    for update in args.updates:
        pin(args.training, args.destination, update)
