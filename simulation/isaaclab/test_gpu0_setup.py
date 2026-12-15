# Author: Codex
"""Exercise the GPU 0 host command without access to Docker or a CUDA device."""
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from simulation.isaaclab import gpu0_seed
from simulation.isaaclab.preflight import verify_gpu

HERE = Path(__file__).resolve().parent


class GPU0Setup(unittest.TestCase):
    def test_wheel_stream_includes_only_verified_file(self):
        with TemporaryDirectory() as folder:
            cache = Path(folder)
            good = b"w" * gpu0_seed.ARGCOMPLETE_SIZE
            (cache / "bad.body").write_bytes(b"x" * len(good))
            with patch.object(gpu0_seed, "ARGCOMPLETE_SHA", sha256(good).hexdigest()):
                output = BytesIO()
                with self.assertRaises(FileNotFoundError):
                    gpu0_seed.send_wheels(cache, output)
                self.assertEqual(output.getvalue(), b"")
                (cache / "good.body").write_bytes(good)
                gpu0_seed.send_wheels(cache, output)
                output.seek(0)
                with tarfile.open(fileobj=output) as stream:
                    name = ".gpu0-wheels/argcomplete-3.8.0-py3-none-any.whl"
                    self.assertEqual(stream.getnames(), [name])
                    self.assertEqual(stream.extractfile(name).read(), good)

    def test_runtime_rejects_gpu1_or_extra_devices(self):
        uuid = "GPU-01234567-abcd-abcd-abcd-0123456789ab"
        model = "NVIDIA RTX A6000"
        row = f"{uuid}, {model}, 00000000:19:00.0, 580.178.04, 49140"
        self.assertEqual(verify_gpu(uuid, row, 1, model)["device"], "cuda:0")
        for inventory in (row.replace(":19:", ":67:"), row + "\n" + row, row.replace("01234567", "87654321")):
            with self.assertRaises(ValueError):
                verify_gpu(uuid, inventory, 1, model)

    def launch(self, mode):
        with TemporaryDirectory() as tmp:
            docker = Path(tmp) / "docker"
            docker.write_text(r'''#!/usr/bin/env bash
set -eu
printf "%s\n" "$*" >> calls
case "$1 $2" in
    "exec jsj-g1-stair-a6000-1")
        case "$3" in
            cat) cat "$SCRIPT" ;;
            git) echo "$REV" ;;
            /isaac-sim/python.sh) echo data; [[ $MODE != interrupted ]] ;;
            *) exit 99 ;;
        esac ;;
    "inspect --type")
        if [[ $5 == "{{.Image}}" ]]; then echo sha256:base; else echo target-id; fi ;;
    "container inspect") [[ $MODE == occupied || $MODE == ready || $MODE == retry ]] ;;
    "inspect -f")
        if [[ $3 == "{{.State.Running}}" ]]; then
            if [[ $MODE == ready ]]; then echo true; else echo false; fi
        elif [[ $MODE == retry ]]; then echo 'sha256:base ae6ca1fca820268c6a0c1fac09b74f916cbe5700 0 false ["0"]'
        elif [[ $MODE == occupied ]]; then echo foreign
        else echo "sha256:base $REV 0 false [\"0\"]"; fi ;;
    "create --name"|"start target-id") ;;
    "exec target-id") [[ $3 == touch || $MODE == ready || ($MODE == retry && $5 == /workspace/.gpu0-seeded) ]] ;;
    "exec -i") cat > received ;;
    "exec -w") bash -n -c "${!#}"; [[ $MODE != failed_check ]] ;;
    "exec -it") bash -n -c "${!#}" ;;
    *) exit 99 ;;
esac
''')
            docker.chmod(0o755)
            env = dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}", MODE=mode, REV="a" * 40,
                       SCRIPT=str(HERE / "start_gpu0.sh"))
            guide = (HERE / "README.md").read_text()
            command = re.search(r"^```bash\n(.*?)^```", guide, re.M | re.S).group(1)
            result = subprocess.run(["bash", "-c", command], cwd=tmp, env=env, timeout=15,
                                    capture_output=True, text=True)
            return result, (Path(tmp) / "calls").read_text()

    def test_fresh_and_repeated_launch(self):
        result, calls = self.launch("fresh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("create --name jsj-g1-stair-a6000-0", calls)
        self.assertIn("--gpus device=0 -e NVIDIA_VISIBLE_DEVICES=0", calls)
        self.assertIn("--entrypoint /usr/bin/sleep sha256:base infinity", calls)
        self.assertIn("exec -i target-id tar", calls)
        self.assertIn("exec -it -w /workspace/g1-edu-loco target-id", calls)
        for option in ("--mount", " --privileged", " -v ", "docker stop", "docker rm"):
            self.assertNotIn(option, calls)
        result, calls = self.launch("ready")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("create --name", calls)
        self.assertNotIn("gpu0_seed.py", calls)
        self.assertIn("exec -it ", calls)

    def test_resume_first_seed_without_replacing_checkout(self):
        result, calls = self.launch("retry")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("create --name", calls)
        self.assertEqual(calls.count("gpu0_seed.py"), 1)
        self.assertIn("gpu0_seed.py --wheels", calls)
        self.assertIn("PIP_NO_INDEX=1 PIP_FIND_LINKS=/workspace/.gpu0-wheels", calls)
        self.assertIn("exec -it ", calls)

    def test_no_shell_when_setup_fails(self):
        for mode in ("occupied", "interrupted", "failed_check"):
            with self.subTest(mode=mode):
                result, calls = self.launch(mode)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("exec -it ", calls)
                if mode == "occupied":
                    self.assertNotIn("start target-id", calls)
                    self.assertNotIn("gpu0_seed.py", calls)
                if mode == "interrupted":
                    self.assertNotIn("touch /workspace/.gpu0-seeded", calls)
