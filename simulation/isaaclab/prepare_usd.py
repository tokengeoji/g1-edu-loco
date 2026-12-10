# Author: Codex (IIC)
"""Fetch the four pinned Unitree G1 29-DOF USD layers and verify every byte."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REVISION = "323e350252b9c3aee9c40acbfdad84f6ce46a5ac"
PREFIX = "G1/29dof/usd/g1_29dof_rev_1_0"
URL = f"https://huggingface.co/datasets/unitreerobotics/unitree_model/resolve/{REVISION}/{PREFIX}"
LAYERS = {
    "g1_29dof_rev_1_0.usd": "cfed730bb043c42708260f25bf3bdf49ac80deed5d5a49384721b8e01059a96e",
    "configuration/g1_29dof_rev_1_0_base.usd": "d9768c942783ae0932f0c3db3558d5283b9a93ba0e561d15d8984f548aa2a65d",
    "configuration/g1_29dof_rev_1_0_physics.usd": "cde4ff0378183e4e2063df1fdcad4060df8247eaf1da777f45e2adea0b6dde22",
    "configuration/g1_29dof_rev_1_0_sensor.usd": "5115364b53bffbb37007af0fd1038336679b66abdae134bc87d0fca9829f9b60",
}


def prepare(root):
    for name, expected in LAYERS.items():
        path = root / PREFIX / name
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == expected:
            continue
        with urlopen(f"{URL}/{name}", timeout=120) as stream:
            content = stream.read(32 * 1024 * 1024 + 1)
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"USD checksum mismatch for {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(content)
        Path(tmp.name).replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.dest)
    print(f"Verified {len(LAYERS)} Unitree USD layers at {args.dest / PREFIX}")
