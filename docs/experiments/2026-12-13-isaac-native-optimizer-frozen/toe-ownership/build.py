"""Build the single opt-in evaluation variant on the exact native-matched evaluator."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

FILES=("prefix.py","screen.py","test_screen.py","audit_guard.py","queue_guard.py","arm_guard.py","replay.py","test_guard.py","stair_entry_bilateral_guard.py","integration.patch")

def build(matched,assets):
    source=matched/"source"
    original=source/"simulation/isaaclab/stair_entry_readiness_v3.py"
    if not original.is_file():raise ValueError("Prepare the native-matched evaluator first")
    folder=matched/"toe-ownership"
    if folder.exists() and any(folder.iterdir()):raise FileExistsError(folder)
    folder.mkdir(parents=True,exist_ok=True)
    for name in FILES:shutil.copyfile(assets/name,folder/name)
    shutil.copytree(source,folder/"source",ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    join=folder/"source"
    subprocess.run(["git","apply","--check",str(folder/"integration.patch")],cwd=join,check=True)
    subprocess.run(["git","apply",str(folder/"integration.patch")],cwd=join,check=True)
    shutil.copyfile(folder/"stair_entry_bilateral_guard.py",join/"simulation/isaaclab/stair_entry_bilateral_guard.py")
    if sha256((join/"simulation/isaaclab/stair_entry_readiness_v3.py").read_bytes()).digest()!=sha256(original.read_bytes()).digest():
        raise ValueError("Original v3 guard changed")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("matched",type=Path);a=p.parse_args()
    build(a.matched.resolve(),Path(__file__).resolve().parent)
