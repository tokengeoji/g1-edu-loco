# Author: Codex (IIC)
"""Fetch and verify the five files in the authors' InstinctMJ Parkour Drive folder."""
import argparse
import hashlib
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

# https://drive.google.com/drive/folders/1B2AP5MEC5hDF7w5ws9oIiRKStL_gRxhE
FILES = {
    "model_57000.pt": ("1Gf6veI_4m7SzgcVugd6QdD_-HNwqRnAw", "ecc8adc5beb2c1a3a7acf1b6640fa2759dd8227f49773d31fdc2fc53e0136fd7"),
    "params/agent.yaml": ("1HulfWJoIrRqaiKIW1TVqIrOjsoRQNEqn", "222f7d6588bceb6283f53a21492ec4fb7aa705bf63e979738fb24f6e3104031b"),
    "params/env.yaml": ("1Nz249SzT6oC_EPCpL0VRFFfUQ9ueyqtq", "e732479c9440d02862ece8ceace7b4db6f6082eda38888c7c50850ab71befec1"),
    "parkour_motion_reference/parkour_motion_without_run.yaml": ("1vpPJh92TxMR6XQcplJz_ltkJfnKfAWaf", "f79e5bbc9207976e1610459ab3727a9e1da6d5c0c6cc75793dcec34b81cb7679"),
    "parkour_motion_reference/parkour_motion_without_run_retargetted.npz": ("1WKmb-gZz5syDaWXz2btrlo5l5a9Neak1", "7cfb7c1dcaa6f2a55a13c4849be9e17b4c960ce4015c500ac0ddfb9d77f4ba5b"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(output):
    for name, (file_id, expected) in FILES.items():
        path = output / name
        if path.exists() and sha256(path) == expected:
            print("Verified", name)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        errors = []
        for base in ("https://drive.usercontent.google.com/download", "https://drive.google.com/u/0/uc"):
            try:
                with NamedTemporaryFile(dir=path.parent, delete=False) as file:
                    partial = Path(file.name)
                    try:
                        url = f"{base}?id={file_id}&export=download&confirm=t"
                        with urlopen(url, timeout=45) as response:
                            shutil.copyfileobj(response, file)
                        file.flush()
                        if sha256(partial) != expected:
                            raise ValueError("download has a different SHA-256")
                        partial.replace(path)
                    finally:
                        partial.unlink(missing_ok=True)
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
            else:
                print("Downloaded and verified", name)
                break
        else:
            raise RuntimeError(f"{name}: {' / '.join(errors)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    fetch(parser.parse_args().output)
