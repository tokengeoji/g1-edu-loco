# Author: Codex
"""Stream clean checkouts and the training inputs from the existing Isaac container."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

WORK = Path("/workspace")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simulation.isaaclab.prepare_usd import LAYERS, PREFIX
from simulation.policy.prepare import FILES

PPO = Path("runs/g1-stable-step-100")
ORT = WORK / "runs/isaac-g1-official-stair-ft-v1/verification/ort-lib"
PPO_SHA = "5f193f2f4c77f57e9c806fa2377624a5bfabedfdaf7bc542950a67a00a9306e9"
ARGCOMPLETE_WHEEL = "argcomplete-3.8.0-py3-none-any.whl"
ARGCOMPLETE_SIZE = 45456
ARGCOMPLETE_SHA = "1fcc7b143e22a22b04629773a40751fb78976bc9cc0912f1fef6c70b51b48ef9"


def send_wheels(cache, output):
    # pip's HTTP cache uses opaque names. Only transfer the exact original wheel.
    for path in cache.rglob("*.body"):
        if path.stat().st_size != ARGCOMPLETE_SIZE:
            continue
        data = path.read_bytes()
        if sha256(data).hexdigest() == ARGCOMPLETE_SHA:
            with tarfile.open(fileobj=output, mode="w|") as stream:
                info = tarfile.TarInfo(".gpu0-wheels/" + ARGCOMPLETE_WHEEL)
                info.size = len(data)
                stream.addfile(info, BytesIO(data))
            return
    raise FileNotFoundError(f"Missing verified {ARGCOMPLETE_WHEEL} in {cache}")


def clone(source, target, remote, branch=None):
    # A fresh Git transport avoids copying worktree links, hooks, config or untracked files.
    subprocess.run(["git", "-c", "advice.detachedHead=false", "clone", "-q", "--no-tags",
                    "--depth=1", *(["--branch", branch] if branch else []),
                    source.as_uri(), target], check=True)
    subprocess.run(["git", "-C", target, "remote", "set-url", "origin", remote], check=True)


def main():
    if sys.argv[1:] == ["--wheels"]:
        return send_wheels(Path.home() / ".cache/pip/http-v2", sys.stdout.buffer)
    if sha256((WORK / PPO / "update-000050.pt").read_bytes()).hexdigest() != PPO_SHA:
        raise ValueError("PPO 50 differs from the GPU 1 reference")
    home = Path.home()
    with TemporaryDirectory() as directory:
        temp = Path(directory)
        clone(ROOT, temp / "g1-edu-loco", "https://github.com/tokengeoji/g1-edu-loco.git", "dev-gpu0")
        clone(WORK / "unitree_rl_lab", temp / "unitree_rl_lab", "https://github.com/unitreerobotics/unitree_rl_lab.git")
        with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as stream:
            for name in ("g1-edu-loco", "unitree_rl_lab"):
                stream.add(temp / name, name)
            for folder, inputs in ((Path("unitree_model") / PREFIX, LAYERS), (Path("stair-model"), FILES)):
                for name in inputs:
                    stream.add(WORK / folder / name, str(folder / name))
            for name in ("update-000050.pt", "fixed-000050.json"):
                stream.add(WORK / PPO / name, str(PPO / name))
            for name in ("onnxruntime", "onnxruntime-1.23.2.dist-info"):
                stream.add(ORT / name, "ort-lib/" + name)
            # Only installed program files. Never copy CLI profiles, credentials or history.
            stream.add((home / ".codex/packages/standalone/current").resolve(), "tools/codex")
            stream.add((home / ".local/bin/agy").resolve(), "tools/agy")
            stream.add((home / ".local/bin/python3").resolve().parents[1], "tools/python")
            settings = home / ".local/share/Development_Settings"
            for name in ("devctl", "kit", "templates", "defaults.json", "choices.json"):
                stream.add(settings / name, "tools/Development_Settings/" + name)


if __name__ == "__main__":
    main()
