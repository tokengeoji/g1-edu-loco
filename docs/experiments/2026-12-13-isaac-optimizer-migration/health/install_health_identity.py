"""Install the native trainer identity check in one run's standalone health_watch.py."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory

from test_health_identity import check


def install(run):
    script = run / "health_watch.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    saved = script.read_bytes()
    patch = Path(__file__).with_name("adaptive-trainer-health.patch")
    command = ["patch", "--batch", "--fuzz=0", "--silent"]
    with TemporaryDirectory(dir=run) as tmp:
        staged = Path(tmp)/script.name
        staged.write_bytes(saved)
        reverse = subprocess.run([*command, "--dry-run", "--reverse", str(staged), str(patch)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if reverse.returncode == 0 and b"def trainer_identity():" in saved:
            check(staged)
            print("Installed monitor already matches the patch.")
            return
        subprocess.run([*command, "--forward", str(staged), str(patch)], check=True)
        check(staged)
        backup = run / ("health_watch.py.before-" + sha256(saved).hexdigest())
        if not backup.exists():
            with backup.open("xb") as stream:
                stream.write(saved)
        if backup.read_bytes() != saved or script.read_bytes() != saved:
            raise ValueError("Source or backup changed while preparing the patch")
        shutil.copymode(script, staged)
        os.replace(staged, script)
        print(f"Installed {script}. Previous source is {backup}.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    install(parser.parse_args().run.resolve(strict=True))
