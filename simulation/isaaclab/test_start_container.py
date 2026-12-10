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
        if image == BASE.replace(":2.3.0@", "@"):
            print("pinned-image-id")
            return 0
        if image != IMAGE:
            raise ValueError(f"Unexpected image: {image}")
        exists = (root / "built").is_file() or mode in {"compatible_image", "digest_tag", "foreign_image"}
        if not exists:
            return 1
        if any("org.opencontainers.image.base.name" in s for s in args):
            print("missing-or-other" if mode in {"foreign_image", "digest_tag"} else BASE)
        elif "{{.Id}}" in args:
            print("foreign-image-id" if mode == "foreign_image" else "pinned-image-id")
        elif "--format" in args:
            print("1" if mode == "training_volume" else "0")
        return 0
    if args[0] == "inspect":
        print("1" if mode == "new_container_mount" else "0")
        return 0
    if args[0] == "exec" and mode == "workspace_init_error":
        return 2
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
        train, = (c for c in calls if c[0] in {"run", "create"})
        self.assertEqual(train[0], "create")
        self.assertIn("--pull=never", train)
        self.assertEqual(train[train.index("--name") + 1], "jsj-g1-stair-a6000-1")
        self.assertIn(IMAGE, train)
        self.assertIn("--ipc=private", train)
        self.assertNotIn("--rm", train)
        self.assertEqual(train.count("--gpus"), 1)
        self.assertEqual(train[train.index("--gpus") + 1], "device=1")
        self.assertIn("NVIDIA_VISIBLE_DEVICES=1", train)
        self.assertEqual(train[train.index("--network") + 1], "bridge")
        self.assertIn("--security-opt=no-new-privileges:true", train)
        for option in train:
            self.assertNotIn(option.split("=")[0], {"--privileged", "--mount", "-v", "--volume",
                                                     "--tmpfs", "--device", "--cap-add"})
            self.assertNotIn(option, {"--ipc=host", "--network=host", "--pid=host"})
        setup, = (c for c in calls if c[0] == "exec")
        self.assertEqual(setup[1], "jsj-g1-stair-a6000-1")
        self.assertLess(setup[-1].index("source simulation/isaaclab/workspace_gpu.sh"),
                        setup[-1].index("bash simulation/isaaclab/prepare.sh"))
        build, = (c for c in calls if "build" in c[:2])
        self.assertIn("FROM " + BASE, dockerfile)
        self.assertIn("org.opencontainers.image.base.name", dockerfile + " ".join(build))
        self.assertEqual(build[build.index("--tag") + 1], IMAGE)
        self.assertEqual(build[build.index("--builder") + 1], "default")
        self.assertIn("-", build)
        self.assertFalse(any(c[0] in {"pull", "tag", "rm", "rmi"} for c in calls))

    def test_stops_before_setup_on_unsafe_or_unavailable_resources(self):
        for mode in ("existing_container", "external_builder", "foreign_image", "training_volume", "new_container_mount"):
            with self.subTest(mode=mode):
                result, calls, _ = self.launch(mode)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any(c[0] in {"start", "exec", "rm", "rmi", "tag"} for c in calls))
                if mode in {"external_builder", "foreign_image", "existing_container"}:
                    self.assertFalse(any("build" in c[:2] for c in calls))
                if mode != "new_container_mount":
                    self.assertFalse(any(c[0] == "create" for c in calls))

    def test_existing_compatible_image(self):
        for mode in ("compatible_image", "digest_tag"):
            with self.subTest(mode=mode):
                result, calls, _ = self.launch(mode)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(any("build" in c[:2] or c[0] == "tag" for c in calls))

    def test_workspace_failure_is_reported_without_creating_another_container(self):
        result, calls, _ = self.launch("workspace_init_error")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Prepared ", result.stdout)
        self.assertEqual([c[0] for c in calls if c[0] in {"run", "create"}], ["create"])

    def test_eula_is_explicit(self):
        result, calls, _ = self.launch("fresh", consent="")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    if Path(sys.argv[0]).name == "docker":
        sys.exit(fake_docker(sys.argv[1:]))
    unittest.main()
