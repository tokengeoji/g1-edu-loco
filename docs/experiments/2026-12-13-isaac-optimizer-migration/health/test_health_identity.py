"""Verify the installed health_watch.py's process selection without ticking its recovery loop."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def load(path):
    spec = importlib.util.spec_from_file_location("run_watch", path)
    watch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(watch)
    return watch


def check(path):
    watch = load(path)
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        watch.RUN = base / "intended-run"
        watch.RUN.mkdir()
        watch.TRAIN = watch.RUN / "training"
        watch.HERE = base / "legacy"
        legacy = (watch.HERE / "stair_train.py", None)
        checkout = base / "checkout"
        script = checkout / "simulation/isaaclab/stair_train.py"
        script.parent.mkdir(parents=True)
        script.touch()
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        subprocess.run(["git", "add", "."], cwd=checkout, check=True)
        subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@localhost",
                        "commit", "-qm", "pin"], cwd=checkout, check=True)
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
        config = dict(schema=1, run=watch.RUN.name, worktree=str(checkout), commit=revision,
                      parent_sha256="f"*64)
        desc = watch.RUN/"adaptive-ppo-launch.json"
        assert watch.trainer_identity() == legacy
        for bad in ["{", "[]", json.dumps(dict(config, run="different-run")),
                    json.dumps(dict(config, commit="a"*40)), json.dumps(dict(config, worktree="relative")),
                    json.dumps(dict(config, worktree=str(script.parent))), json.dumps(dict(config, schema=2)),
                    json.dumps(dict(config, parent_sha256="wrong"))]:
            desc.write_text(bad)
            assert watch.trainer_identity() == legacy
        desc.write_text(json.dumps(config))
        target = watch.trainer_identity()
        assert target == (script, config["parent_sha256"])
        opts = ["--output", str(watch.TRAIN), "--adaptive-official-ppo", "--optimizer-parent-sha256", "f"*64]
        assert watch.matches_trainer(["python3", "-u", str(script.relative_to(checkout)), *opts], checkout, *target)
        assert watch.matches_trainer(["python3.11", str(script), *opts], base, *target)
        assert watch.matches_trainer(["python3", str(legacy[0]), "--output", str(watch.TRAIN)], base, *legacy)
        for args in [
            ["python3", str(script), "--output", str(base/"other-run/training"), *opts[2:]],
            ["python3", str(script), *opts[:-1], "e"*64],
            ["python3", str(script), "--output", str(watch.TRAIN)],
            ["python3", str(script), *opts, "--output", str(watch.TRAIN)],
            ["python3", "other.py", str(script), *opts],
            ["python3", "-m", "evaluation", str(script), *opts],
            ["python.sh", str(script), *opts]
        ]:
            assert not watch.matches_trainer(args, checkout, *target), args
    print("Descriptor binding, legacy fallback, native argv and negative controls passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("watch", type=Path)
    check(p.parse_args().watch)
