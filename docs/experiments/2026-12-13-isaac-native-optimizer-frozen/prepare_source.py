"""Build an isolated, pinned Isaac evaluator and copy the frozen 311/315 experiment scripts into it."""
import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

FILES=("protocol.json","initial_exposure.py","test_initial.py","arm.py","pipeline.py","audit.py")

def prepare(repo,work,assets):
    protocol=json.loads((assets/"protocol.json").read_text())
    commit=protocol["parent_git"]
    if work.exists() and any(work.iterdir()):
        raise FileExistsError(f"Choose a new experiment directory, found existing files in {work}")
    source=work/"source"
    source.mkdir(parents=True)
    pathspec=("simulation","config","docs/experiments/2026-12-09-hiking-reproduction/hardware-capability.csv")
    data=subprocess.check_output(["git","-C",str(repo),"archive",commit,*pathspec])
    with tarfile.open(fileobj=io.BytesIO(data),mode="r:") as archive:
        archive.extractall(source,filter="data")
    for name in FILES:
        shutil.copyfile(assets/name,work/name)
    width=source/"simulation/isaaclab/stair_width_evaluation.py"
    text=width.read_text()
    needle="        from simulation.isaaclab.stair_vector_env import StairVectorEnv"
    assert text.count(needle)==1
    width.write_text(text.replace(needle,
        "        from simulation.isaaclab.stair_frozen_initial import frozen_camera\n"
        "        VectorStairDepth = frozen_camera(VectorStairDepth)\n"+needle))
    shutil.copyfile(assets/"initial_exposure.py",source/"simulation/isaaclab/stair_frozen_initial.py")
    print(f"{commit}\n{work}")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    prepare(args.repo.resolve(),args.output.resolve(),Path(__file__).resolve().parent)
