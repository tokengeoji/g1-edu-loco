#!/usr/bin/env python3
# Author: Codex (IIC)
"""Run the SSH terminal instructions without a Docker daemon or a network connection."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
IMAGE = "jsj-g1-isaaclab:2.3.0"
NAME = "jsj-g1-stair-a6000-1"
CUDA = "nvidia/cuda:12.8.1-base-ubuntu22.04"
GPU = "GPU-01234567-abcd-abcd-abcd-0123456789ab"
BUS = "00000000:67:00.0"
IMAGE_ID = "sha256:" + "1" * 64
URL = "https://github.com/tokengeoji/g1-edu-loco.git"


def fake_docker(args):
    log = Path(os.environ["TEST_FOLDER"]) / "calls.jsonl"
    mode = os.environ["TEST_MODE"]
    with log.open("a") as stream:
        stream.write(json.dumps(args) + "\n")
    tagged = log.with_name("tagged")
    if args[:2] == ["container", "inspect"]:
        return 0 if mode == "occupied" else 1
    if args[0] == "run":
        if CUDA in args:
            if mode == "wrong_gpu" or f"--id={BUS}" not in args:
                return 6
            print(GPU)
            return 0
        if IMAGE in args:
            return 125 if mode == "occupied" else 0
    if args[0] == "pull":
        return 0
    if args[:2] == ["image", "tag"]:
        tagged.touch()
        return 0
    if args[:2] == ["image", "inspect"]:
        if args[-1] == IMAGE and mode not in {"reuse", "foreign"} and not tagged.exists():
            return 1
        fmt = " ".join(args[:-1])
        fields = []
        if ".Id" in fmt:
            fields.append("different" if args[-1] == IMAGE and mode == "foreign" else IMAGE_ID)
        if ".Config.Volumes" in fmt:
            fields.append("1" if mode == "volumes" else "0")
        print(" ".join(fields))
        return 0
    raise ValueError(f"Unexpected Docker command: {args}")


class SshSetupTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.bin = self.temp / "bin"
        self.bin.mkdir()
        shim = self.bin / "docker"
        shutil.copyfile(__file__, shim)
        shim.chmod(0o755)
        # Exclude network protocols even if git is accidentally called on the host.
        self.env = dict(os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", TEST_FOLDER=temp.name,
                        GIT_ALLOW_PROTOCOL="file", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        blocks = re.findall(r"^```bash\n(.*?)^```", (HERE / "README.md").read_text(), re.M | re.S)
        self.recipe, = (block for block in blocks if "git clone " in block and "docker run " in block)

    def run_recipe(self, mode):
        result = subprocess.run(["/bin/bash", "-c", self.recipe], cwd=self.temp,
                                env=dict(self.env, TEST_MODE=mode), stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=20)
        calls = self.temp / "calls.jsonl"
        records = [] if not calls.exists() else [json.loads(line) for line in calls.read_text().splitlines()]
        calls.unlink(missing_ok=True)
        (self.temp / "tagged").unlink(missing_ok=True)
        return result, records

    def work_command(self, mode="fresh"):
        result, calls = self.run_recipe(mode)
        self.assertEqual(result.returncode, 0, result.stderr)
        work, = (args for args in calls if args[0] == "run" and IMAGE in args)
        return work, calls

    def test_documented_setup(self):
        work, calls = self.work_command()
        probe, = (args for args in calls if args[0] == "run" and CUDA in args)
        self.assertEqual(probe[probe.index("--gpus") + 1], "device=1")
        self.assertEqual(work[work.index("--name") + 1], NAME)
        self.assertEqual(work[work.index("--gpus") + 1], f"device={GPU}")
        self.assertIn(f"G1_EXPECTED_GPU_UUID={GPU}", work)
        self.assertEqual(work[work.index("--workdir") + 1], "/workspace")
        self.assertIn(f"--id={BUS}", probe)
        self.assertIn("git clone ", work[-1])
        self.assertIn("open_workspace.sh", work[-1])
        self.assertFalse((self.temp / "g1-edu-loco").exists())
        for args in (probe, work):
            self.assertTrue(args[args.index("--name") + 1].startswith("jsj-"))
            self.assertNotIn("--privileged", args)
            self.assertNotIn("--mount", args)
            self.assertNotIn("-v", args)
        self.assertEqual([c[-1] for c in calls if c[:2] == ["image", "tag"]], [IMAGE])
        _, reuse_calls = self.work_command("reuse")
        self.assertFalse(any(c[:2] == ["image", "tag"] for c in reuse_calls))

    def test_refused_conditions(self):
        for mode in ("occupied", "foreign", "volumes", "wrong_gpu"):
            with self.subTest(mode=mode):
                result, calls = self.run_recipe(mode)
                self.assertNotEqual(result.returncode, 0)
                if mode != "occupied":
                    self.assertFalse(any(c[0] == "run" and IMAGE in c for c in calls))
                if mode == "foreign":
                    self.assertFalse(any(c[:2] == ["image", "tag"] for c in calls))

    def test_initial_clone_and_restart(self):
        work, _ = self.work_command()
        workspace = self.temp / "workspace"
        remote = self.temp / "remote"
        remote.mkdir()
        workspace.mkdir()
        sdk = remote / "simulation/isaaclab"
        sdk.mkdir(parents=True)

        def sandbox(text):
            return text.replace("/workspace/", str(workspace) + "/").replace("/.dockerenv", str(self.temp / "dockerenv"))

        (self.temp / "dockerenv").touch()
        (sdk / "open_workspace.sh").write_text(sandbox((HERE / "open_workspace.sh").read_text()))
        (sdk / "prepare.sh").write_text('echo prepared >> "$TEST_FOLDER/prepare-calls"\n')
        git = ["git", "-C", str(remote)]
        subprocess.run(git + ["init", "-q", "-b", "jsj"], env=self.env, check=True)
        subprocess.run(git + ["add", "."], env=self.env, check=True)
        commit = ["-c", "user.name=fixture", "-c", "user.email=fixture@invalid", "commit", "-qm"]
        subprocess.run(git + commit + ["initial"], env=self.env, check=True)
        expected = subprocess.check_output(git + ["rev-parse", "HEAD"], env=self.env, text=True).strip()

        # Only isolate GPU output and the final interactive shell. Clone, pinning and
        # first-run preparation use the same shell snippets that run in the container.
        for name, script in {
            "nvidia-smi": f"echo '{GPU}, NVIDIA RTX A6000, {BUS}'",
            "bash": 'if [ "$1" = "-i" ]; then echo "shell ready: $G1_SOURCE_COMMIT"; else exec /bin/bash "$@"; fi',
        }.items():
            path = self.bin / name
            path.write_text("#!/bin/sh\n" + script + "\n")
            path.chmod(0o755)
        env = dict(self.env, G1_EXPECTED_GPU_UUID=GPU, GIT_CONFIG_COUNT="1",
                   GIT_CONFIG_KEY_0=f"url.{remote.as_uri()}.insteadOf", GIT_CONFIG_VALUE_0=URL)
        for _ in range(2):
            r = subprocess.run(["/bin/bash", "-ec", sandbox(work[-1])], env=env, cwd=workspace,
                               capture_output=True, text=True, timeout=15)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(expected, r.stdout)
        self.assertEqual((self.temp / "prepare-calls").read_text().splitlines(), ["prepared"])
        self.assertEqual((workspace / ".jsj-g1-source-commit").read_text().strip(), expected)
        subprocess.run(["git", "-C", str(workspace / "g1-edu-loco"), *commit,
                        "changed checkout", "--allow-empty"], env=env, check=True)
        drift = subprocess.run(["/bin/bash", "-ec", sandbox(work[-1])], env=env, cwd=workspace,
                               capture_output=True, text=True, timeout=15)
        self.assertNotEqual(drift.returncode, 0)
        self.assertEqual((self.temp / "prepare-calls").read_text().splitlines(), ["prepared"])


if __name__ == "__main__":
    if Path(sys.argv[0]).name == "docker":
        sys.exit(fake_docker(sys.argv[1:]))
    unittest.main()
