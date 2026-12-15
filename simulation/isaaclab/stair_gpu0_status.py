# Author: Codex
"""Show the last recorded GPU 0 stair metrics without loading a checkpoint or querying CUDA."""

import argparse
import json
from pathlib import Path
import re


DEFAULT_RUN = Path("/workspace/runs/g1-stair-17x33-gpu0")
FIELDS = (
    "update", "streak", "passed", "lanes", "transitions", "seconds", "collection_seconds",
    "ppo_seconds", "transitions_per_second", "gpu_utilization_pct", "device_used_mib",
    "peak_torch_mib", "policy_loss", "value_loss", "entropy", "post_update_exact_kl",
    "explained_variance", "mean_return", "directions", "reward_means", "regularization_to_positive",
)
PROGRESS = re.compile(
    r"^(?:stage 1 update \d+(?: \d+ transitions in [\d.]+s)?|Evaluation \d+|Collecting update \d+|Evaluating update \d+|Rollout \d+/\d+|Evaluating the PPO 50 mean|Baseline)\b",
    re.IGNORECASE,
)


def summary(path):
    if path is None or not path.is_file():
        return None
    data = json.loads(path.read_text())
    return {key: data[key] for key in FIELDS if key in data}


def last_progress(path):
    if not path.is_file():
        return None
    # Isaac logs can be large. Emit only known progress tokens, never arbitrary log text.
    with path.open("rb") as log:
        log.seek(max(0, path.stat().st_size - 262144))
        for line in reversed(log.read().decode(errors="replace").splitlines()):
            if match := PROGRESS.match(line):
                return match.group()
    return None


def status(root):
    def latest(prefix):
        return max(root.glob(prefix + "-" + "[0-9]" * 6 + ".json"), default=None)

    marker = root / "stage-1-complete.json"
    return {
        "run": str(root),
        "baseline": summary(root / "baseline.json"),
        "latest_update": summary(latest("update")),
        "latest_eval": summary(latest("eval")),
        "completion": json.loads(marker.read_text()) if marker.is_file() else None,
        "checkpoints": {
            path.name: str(path.readlink()) if path.is_symlink() else None
            for path in (root / "latest.pt", root / "best.pt")
        },
        "last_progress": last_progress(root / "stage-1.log"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", default=DEFAULT_RUN)
    print(json.dumps(status(parser.parse_args().run), indent=2, ensure_ascii=False, allow_nan=False))
