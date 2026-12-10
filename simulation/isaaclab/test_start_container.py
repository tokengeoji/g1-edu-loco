#!/usr/bin/env python3
# Author: Codex (IIC)
"""Exercise the SSH Docker launcher's argv with a local stand-in for the Docker CLI."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
ENDPOINT = "ssh://operator@fixture.invalid"
GPU = "GPU-12345678-1234-1234-1234-123456789abc"
CUDA = "nvidia/cuda:12.8.1-base-ubuntu22.04"
IMAGE = "jsj-g1-isaaclab:2.3.0"
BASE = ("nvcr.io/nvidia/isaac-lab:2.3.0@sha256:"
        "f1eae1f847cc77e00738d919138d78dde9a12589da9a83b4909555a4abeddb20")


def fake_docker(args):
    root = Path(os.environ["TEST_STATE"])
    mode = os.environ["TEST_MODE"]
    if args[:2] != ["--host", ENDPOINT]:
        raise ValueError(f"Unexpected daemon selection: {args}")
    args = args[2:]
    with (root / "calls.jsonl").open("a") as log:
        log.write(json.dumps(args) + "\n")
    if args[:2] == ["container", "inspect"]:
        return 0 if mode == "existing_container" else 1
    if args[:2] == ["buildx", "inspect"]:
        print("Driver: docker-container" if mode == "external_builder" else "Driver: docker")
        return 0
    if args[:2] == ["buildx", "build"] or args[0] == "build":
        (root / "built").write_text(sys.stdin.read())
        return 0
    if args[:2] == ["image", "inspect"]:
        image = args[-1]
        if image == CUDA:
            if mode == "missing_cuda":
                return 1
            print("1" if mode == "cuda_volume" else "0")
            return 0
        if image != IMAGE:
            raise ValueError(f"Unexpected image: {image}")
        exists = (root / "built").is_file() or mode in {"compatible_image", "foreign_image"}
        if not exists:
            return 1
        if any("org.opencontainers.image.base.name" in s for s in args):
            print("other-base" if mode == "foreign_image" else BASE)
        elif "--format" in args:
            print("1" if mode == "training_volume" else "0")
        return 0
    if args[0] == "run":
        if mode == "probe_name_in_use":
            return 125
        pci = "00000000:17:00.0" if mode == "wrong_pci" else "00000000:67:00.0"
        print(f"{GPU}, NVIDIA RTX A6000, {pci}")
        if mode == "two_gpus":
            print(f"GPU-abcdef12-abcd-abcd-abcd-abcdef123456, NVIDIA RTX A6000, {pci}")
        return 0
    if args[0] == "inspect":
        print("1" if mode == "new_container_mount" else "0")
        return 0
    if args[0] in {"create", "start", "exec"}:
        return 0
    raise ValueError(f"Unexpected Docker invocation: {args}")


class LauncherTest(unittest.TestCase):
    def launch(self, mode, consent="Y"):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            docker = root / "docker"
            shutil.copyfile(__file__, docker)
            docker.chmod(0o755)
            ssh = root / "ssh"
            ssh.write_text('#!/bin/sh\n: > "$TEST_STATE/unexpected-ssh"\nexit 99\n')
            ssh.chmod(0o755)
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", TEST_STATE=folder,
                       ACCEPT_EULA=consent, TEST_MODE=mode)
            result = subprocess.run(["bash", str(HERE / "start_container.sh"), ENDPOINT], env=env,
                                    capture_output=True, text=True, timeout=30)
            log = root / "calls.jsonl"
            self.assertFalse((root / "unexpected-ssh").exists(), "SSH must go exclusively through the Docker CLI")
            calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            dockerfile = (root / "built").read_text() if (root / "built").exists() else ""
            return result, calls, dockerfile

    def test_fresh_project_uses_one_gpu_and_prefixed_names(self):
        result, calls, dockerfile = self.launch("fresh")
        self.assertEqual(result.returncode, 0, result.stderr)
        probe, = (c for c in calls if c[0] == "run")
        train, = (c for c in calls if c[0] == "create")
        self.assertIn("--pull=never", probe)
        self.assertIn(CUDA, probe)
        self.assertEqual(probe[probe.index("--name") + 1], "jsj-g1-stair-gpu1-probe")
        self.assertEqual(train[train.index("--name") + 1], "jsj-g1-stair-a6000-1")
        self.assertIn(IMAGE, train)
        self.assertIn("--ipc=private", train)
        self.assertIn("--rm", probe)
        self.assertNotIn("--rm", train)
        for call, device, network in ((probe, "1", "none"), (train, GPU, "bridge")):
            self.assertEqual(call.count("--gpus"), 1)
            self.assertEqual(call[call.index("--gpus") + 1], f"device={device}")
            self.assertIn(f"NVIDIA_VISIBLE_DEVICES={device}", call)
            self.assertEqual(call[call.index("--network") + 1], network)
            self.assertIn("--security-opt=no-new-privileges:true", call)
            for option in call:
                self.assertNotIn(option.split("=")[0], {"--privileged", "--mount", "-v", "--volume",
                                                         "--tmpfs", "--device", "--cap-add"})
                self.assertNotIn(option, {"--ipc=host", "--network=host", "--pid=host"})
        build, = (c for c in calls if "build" in c[:2])
        self.assertIn("FROM " + BASE, dockerfile)
        self.assertIn("org.opencontainers.image.base.name", dockerfile + " ".join(build))
        self.assertEqual(build[build.index("--tag") + 1], IMAGE)
        self.assertEqual(build[build.index("--builder") + 1], "default")
        self.assertIn("-", build)
        self.assertFalse(any(c[0] in {"pull", "tag", "rm", "rmi"} for c in calls))

    def test_stops_before_setup_on_unsafe_or_unavailable_resources(self):
        for mode in ("existing_container", "probe_name_in_use", "external_builder", "foreign_image", "two_gpus",
                     "wrong_pci", "cuda_volume", "training_volume", "new_container_mount", "missing_cuda"):
            with self.subTest(mode=mode):
                result, calls, _ = self.launch(mode)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any(c[0] in {"start", "exec", "rm", "rmi", "tag"} for c in calls))
                if mode in {"external_builder", "foreign_image", "existing_container"}:
                    self.assertFalse(any("build" in c[:2] for c in calls))
                if mode != "new_container_mount":
                    self.assertFalse(any(c[0] == "create" for c in calls))

    def test_existing_compatible_image(self):
        result, calls, _ = self.launch("compatible_image")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any("build" in c[:2] or c[0] == "tag" for c in calls))

    def test_eula_is_explicit(self):
        result, calls, _ = self.launch("fresh", consent="")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    if Path(sys.argv[0]).name == "docker":
        sys.exit(fake_docker(sys.argv[1:]))
    unittest.main()
