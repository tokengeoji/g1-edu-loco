#!/usr/bin/env python3
# Author: Codex (IIC)
"""Run the SSH terminal instructions without a Docker daemon or a network connection."""
import json
import os
from pathlib import Path
import pty
import re
from select import select
import shutil
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
IMAGE = "jsj-g1-isaaclab:2.3.0"
NAME = "jsj-g1-stair-a6000-0"
GPU = "GPU-01234567-abcd-abcd-abcd-0123456789ab"
BUS = "00000000:19:00.0"
URL = "https://github.com/tokengeoji/g1-edu-loco.git"


def fake_docker(args):
    log = Path(os.environ["TEST_FOLDER"]) / "calls.jsonl"
    mode = os.environ["TEST_MODE"]
    with log.open("a") as stream:
        stream.write(json.dumps(args) + "\n")
    if args[0] == "run" and IMAGE in args:
        return 125 if mode == "occupied" else 0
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
        return result, records

    def work_command(self, mode="fresh"):
        result, calls = self.run_recipe(mode)
        self.assertEqual(result.returncode, 0, result.stderr)
        work, = (args for args in calls if args[0] == "run" and IMAGE in args)
        return work, calls

    def test_documented_setup(self):
        work, calls = self.work_command()
        self.assertEqual(calls, [work])
        self.assertEqual(work[work.index("--name") + 1], NAME)
        self.assertEqual(work[work.index("--gpus") + 1], "device=0")
        self.assertIn("NVIDIA_VISIBLE_DEVICES=0", work)
        self.assertFalse(any(arg.startswith("G1_EXPECTED_GPU_UUID=") for arg in work))
        self.assertIn("--pull=never", work)
        self.assertNotIn("--rm", work)
        self.assertEqual(work[work.index("--workdir") + 1], "/workspace")
        self.assertIn("git clone ", work[-1])
        self.assertIn("--branch dev-gpu0 ", work[-1])
        self.assertIn("open_workspace.sh", work[-1])
        self.assertFalse((self.temp / "g1-edu-loco").exists())
        for flag in ("--privileged", "--mount", "-v", "--volume"):
            self.assertNotIn(flag, work)

    def test_existing_container_is_preserved(self):
        result, calls = self.run_recipe("occupied")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(any(c[0] in {"rm", "stop", "start", "restart", "rename", "exec"} for c in calls))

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
        for name in ("open_workspace.sh", "workspace_gpu.sh"):
            (sdk / name).write_text(sandbox((HERE / name).read_text()))
        (sdk / "prepare.sh").write_text('[[ ! -f "$TEST_FOLDER/offline" ]] || exit 19\n'
                                        'echo prepared >> "$TEST_FOLDER/prepare-calls"\n')
        git = ["git", "-C", str(remote)]
        subprocess.run(git + ["init", "-q", "-b", "dev-gpu0"], env=self.env, check=True)
        subprocess.run(git + ["add", "."], env=self.env, check=True)
        commit = ["-c", "user.name=fixture", "-c", "user.email=fixture@invalid", "commit", "-qm"]
        subprocess.run(git + commit + ["initial"], env=self.env, check=True)
        expected = subprocess.check_output(git + ["rev-parse", "HEAD"], env=self.env, text=True).strip()

        # Only isolate GPU output and the final interactive shell. Clone, pinning and
        # first-run preparation use the same shell snippets that run in the container.
        for name, script in {
            "nvidia-smi": 'printf "%s\\n" "$TEST_GPU_ROWS"',
            "bash": 'if [ "$1" = "-i" ]; then echo "shell ready: $G1_SOURCE_COMMIT"; else exec /bin/bash "$@"; fi',
        }.items():
            path = self.bin / name
            path.write_text("#!/bin/sh\n" + script + "\n")
            path.chmod(0o755)
        env = dict(self.env, GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0=f"url.{remote.as_uri()}.insteadOf",
                   GIT_CONFIG_VALUE_0=URL)
        env.pop("G1_EXPECTED_GPU_UUID", None)
        inventory = f"{GPU}, NVIDIA RTX A6000, {BUS}"

        def start(rows):
            return subprocess.run(["/bin/bash", "-ec", sandbox(work[-1])], env=dict(env, TEST_GPU_ROWS=rows),
                                  cwd=workspace, capture_output=True, text=True, timeout=15)

        for invalid in ("", inventory.replace(GPU, "GPU-invalid"), inventory.replace(BUS, "00000000:67:00.0"),
                        inventory.replace("RTX A6000", "RTX 6000 Ada"), inventory + "\n" + inventory):
            with self.subTest(invalid=invalid):
                self.assertNotEqual(start(invalid).returncode, 0)
                self.assertFalse((self.temp / "prepare-calls").exists())
        offline = self.temp / "offline"
        offline.touch()
        failed = start(inventory)
        self.assertEqual(failed.returncode, 19)
        self.assertIn("setup incomplete", failed.stderr)
        master, slave = pty.openpty()
        try:
            shell = subprocess.run(["/bin/bash", "-ec", sandbox(work[-1])], cwd=workspace,
                                   env=dict(env, TEST_GPU_ROWS=inventory), stdin=slave, stdout=slave,
                                   stderr=subprocess.PIPE, text=True, timeout=15)
            self.assertEqual(shell.returncode, 0, shell.stderr)
            self.assertIn("setup incomplete", shell.stderr)
            self.assertTrue(select([master], [], [], 1)[0], "Interactive setup did not enter the recovery shell")
            self.assertIn("shell ready:", os.read(master, 4096).decode())
        finally:
            os.close(slave)
            os.close(master)
        self.assertFalse((workspace / ".jsj-g1-prepared-commit").exists())
        offline.unlink()
        for _ in range(2):
            r = start(inventory)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(expected, r.stdout)
        self.assertEqual((workspace / ".jsj-g1-gpu-uuid").read_text().strip(), GPU)
        different_gpu = inventory.replace(GPU, "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
        self.assertNotEqual(start(different_gpu).returncode, 0)
        self.assertEqual((self.temp / "prepare-calls").read_text().splitlines(), ["prepared"])
        self.assertEqual((workspace / ".jsj-g1-source-commit").read_text().strip(), expected)
        subprocess.run(["git", "-C", str(workspace / "g1-edu-loco"), *commit,
                        "changed checkout", "--allow-empty"], env=env, check=True)
        drift = start(inventory)
        self.assertNotEqual(drift.returncode, 0)
        self.assertEqual((self.temp / "prepare-calls").read_text().splitlines(), ["prepared"])


if __name__ == "__main__":
    if Path(sys.argv[0]).name == "docker":
        sys.exit(fake_docker(sys.argv[1:]))
    unittest.main()
