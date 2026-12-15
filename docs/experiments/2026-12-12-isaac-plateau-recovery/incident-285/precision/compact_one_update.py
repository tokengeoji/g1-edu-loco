"""Create a separate, self-terminating one-update Isaac PPO experiment from a prepared compact run."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from compact_continuation import digest, read, require, runtime_env, write


def prepare(parent, target):
    parent = parent.resolve(strict=True)
    target = target.resolve()
    here = Path(__file__).resolve().parent
    require(not target.exists() and not target.is_relative_to(parent), "Use a new isolated directory")
    require(
        read(parent / "training/session.json")["status"] == "prepared",
        "Require an unstarted prepared compact parent",
    )
    src = parent / "source"
    rel = "simulation/isaaclab/stair_train.py"
    subprocess.run(
        ["/isaac-sim/python.sh", str(parent / "verify.py"), "verify", str(parent)],
        cwd=src,
        env=runtime_env(src),
        check=True,
    )
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "stage"
        shutil.copytree(parent, stage, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        code = stage / "source"
        t = stage / "training"
        record = read(stage / "compact-lineage.json")
        hashes = read(stage / "source-hashes.json")
        patch = here / "compact-one-update.patch"
        before = digest(code / rel)
        require(before == hashes[rel], "Unexpected trainer source")
        subprocess.run(["git", "apply", "--check", str(patch)], cwd=code, check=True)
        subprocess.run(["git", "apply", str(patch)], cwd=code, check=True)
        hashes[rel] = digest(code / rel)
        m = read(t / "manifest.json")
        argv = m["argv"]
        argv[argv.index("--output") + 1] = str(target / "training")
        require(before == m["source_sha256"][rel], "Conflicting trainer hashes")
        m["source_sha256"][rel] = hashes[rel]
        m["bounded_layout_experiment"] = {
            "parent_sha256": record["layout"]["parent_sha256"],
            "target_update": record["layout"]["parent_update"] + 1,
            "starting_rollout": record["rollouts_attempted"],
            "allowed_attempts": 3,
            "completion": "one accepted update plus local checkpoint pin and two frozen panels",
        }
        for p, obj in [(stage / "source-hashes.json", hashes), (t / "manifest.json", m)]:
            p.unlink()
            write(p, obj)
        record.update(
            child_manifest_sha256=digest(t / "manifest.json"),
            code_inventory_sha256=digest(stage / "source-hashes.json"),
            bounded_patch_sha256=digest(patch),
            unbounded_training_source_sha256=before,
            bounded_training_source_sha256=hashes[rel],
            unbounded_manifest_sha256=digest(parent / "training/manifest.json"),
            bounded=m["bounded_layout_experiment"],
            command=["/isaac-sim/python.sh", "-u", *argv],
        )
        lineage = stage / "compact-lineage.json"
        lineage.unlink()
        write(lineage, record)
        subprocess.run(
            ["/isaac-sim/python.sh", str(stage / "verify.py"), "verify", str(stage)],
            cwd=code,
            env=runtime_env(code),
            check=True,
        )
        stage.rename(target)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    print(json.dumps(prepare(args.parent, args.target), indent=2))
