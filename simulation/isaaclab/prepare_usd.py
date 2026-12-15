# Author: Codex (IIC)
"""Fetch the four pinned Unitree G1 29-DOF USD layers and verify every byte."""
import argparse
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import urlopen

REVISION = "323e350252b9c3aee9c40acbfdad84f6ce46a5ac"
GITHUB_REVISION = "b6a8942b0803b6c137e58cef12beb4b03e4a2fa7"
PREFIX = "G1/29dof/usd/g1_29dof_rev_1_0"
URL = f"https://huggingface.co/datasets/unitreerobotics/unitree_model/resolve/{REVISION}/{PREFIX}"
SOURCES = (URL, f"https://media.githubusercontent.com/media/unitreerobotics/unitree_model/{GITHUB_REVISION}/{PREFIX}")
LAYERS = {
    "g1_29dof_rev_1_0.usd": "cfed730bb043c42708260f25bf3bdf49ac80deed5d5a49384721b8e01059a96e",
    "configuration/g1_29dof_rev_1_0_base.usd": "d9768c942783ae0932f0c3db3558d5283b9a93ba0e561d15d8984f548aa2a65d",
    "configuration/g1_29dof_rev_1_0_physics.usd": "cde4ff0378183e4e2063df1fdcad4060df8247eaf1da777f45e2adea0b6dde22",
    "configuration/g1_29dof_rev_1_0_sensor.usd": "5115364b53bffbb37007af0fd1038336679b66abdae134bc87d0fca9829f9b60",
}


def fetch(name, expected):
    sources = SOURCES
    failures = []
    for attempt in range(2):
        if attempt:
            sleep(2)
        retry = []
        for source in sources:
            host = urlsplit(source).hostname
            try:
                with urlopen(f"{source}/{name}", timeout=30) as stream:
                    content = stream.read(32 * 1024 * 1024 + 1)
            except HTTPError as exc:
                message = f"HTTP {exc.code}"
                if exc.code in (408, 429) or 500 <= exc.code < 600:
                    retry.append(source)
                exc.close()
            except (OSError, HTTPException) as exc:
                reason = getattr(exc, "reason", exc)
                message = type(reason).__name__
                if getattr(reason, "errno", None) is not None:
                    message += f" (errno {reason.errno})"
                retry.append(source)
            else:
                actual = sha256(content).hexdigest()
                if actual != expected:
                    raise ValueError(f"USD checksum mismatch for {host}/{name}: expected {expected}, received {actual}")
                print(f"Verified {name} from {host}", flush=True)
                return content
            failures.append(f"{host}: {message}")
            print(f"USD fetch {name} via {host}, attempt {attempt + 1}: {message}", file=sys.stderr, flush=True)
        if not retry:
            break
        sources = retry
    raise RuntimeError(f"Could not download {name}: {', '.join(failures)}")


def prepare(root):
    for name, expected in LAYERS.items():
        path = root / PREFIX / name
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == expected:
            continue
        content = fetch(name, expected)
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
