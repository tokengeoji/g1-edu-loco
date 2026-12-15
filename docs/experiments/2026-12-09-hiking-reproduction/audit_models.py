# Author: Codex (IIC)
"""Read-only release inventory. Print JSON to stdout; no model execution."""
import argparse
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnx
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from simulation.policy import prepare
from simulation.policy.upstream import fetch

LAB = "de6b92f01eb155d51f30e8ed1ea7aecd2eb1f057"
MJ = "6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb"
UNITREE = "1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d"
LAB_DIR = "source/instinctlab/instinctlab/tasks/parkour"
MJ_DIR = "src/instinct_mj/tasks/parkour"


def digest(data, expected=None):
    value = hashlib.sha256(data).hexdigest()
    if expected is not None and value != expected:
        raise ValueError("SHA-256 mismatch: " + value)
    return {"sha256": value, "bytes": len(data)}


def port(value):
    spec = value.type.tensor_type
    return dict(name=value.name, dtype=onnx.TensorProto.DataType.Name(spec.elem_type),
                shape=[item.dim_value for item in spec.shape.dim])


def graph(data):
    model = onnx.load_model_from_string(data)
    onnx.checker.check_model(model)
    return dict(input=[port(i) for i in model.graph.input], output=[port(i) for i in model.graph.output],
                opset={x.domain or "ai.onnx": x.version for x in model.opset_import},
                nodes=[n.op_type for n in model.graph.node],
                weights={w.name: list(w.dims) for w in model.graph.initializer})


def audit(args):
    manifest = dict(base_commit="bf58af9ba56dd2c85095b999b52a227c21ba23b7",
                    inspection_versions=dict(python=sys.version.split()[0], onnx=onnx.__version__,
                                             torch=torch.__version__, numpy=np.__version__))
    manifest["command"] = [sys.executable, *sys.argv]
    if args.lab_container:
        def run(*command):
            return subprocess.check_output(command, text=True).strip()
        manifest["runtime"] = {
            "lab_container": args.lab_container,
            "lab_image": run("docker", "inspect", args.lab_container, "--format", "{{.Image}}"),
            "lab_versions": json.loads(run("docker", "exec", args.lab_container, "python", "-c",
                                          "import json,sys,mujoco,onnxruntime,numpy; "
                                          "print(json.dumps([sys.version.split()[0],mujoco.__version__,"
                                          "onnxruntime.__version__,numpy.__version__]))")),
            "lab_version_keys": ["python", "mujoco", "onnxruntime", "numpy"],
            "instinctmj_image_tag": args.mj_image,
            "instinctmj_image_id": run("docker", "image", "inspect", args.mj_image, "--format", "{{.Id}}"),
            "native_versions_evidence": "../2026-12-07-paper-original/native-play.json",
        }
    manifest["zip"] = dict(**digest(args.archive.read_bytes(), prepare.ZIP_HASH),
                           source=prepare.URL, license="UNKNOWN (assets)", members={})
    with ZipFile(args.archive) as archive:
        for name in archive.namelist():
            if not name.startswith("data&model/") or name.endswith("/"):
                continue
            data = archive.read(name)
            stair_prefix = "data&model/checkpoints/parkour_onboard_preview_stair/"
            expected = prepare.FILES.get(name[len(stair_prefix):]) if name.startswith(stair_prefix) else None
            entry = digest(data, expected)
            if name.endswith(".onnx"):
                entry["graph"] = graph(data)
            if name.endswith(".npz"):
                with np.load(io.BytesIO(data), allow_pickle=False) as motion:
                    entry["arrays"] = {k: dict(shape=list(motion[k].shape), dtype=str(motion[k].dtype))
                                       for k in motion.files}
                    entry["framerate"] = float(motion["framerate"].item())
                    entry["joint_names"] = motion["joint_names"].tolist()
            manifest["zip"]["members"][name] = entry

    manifest["mj_drive"] = {}
    for name, (file_id, expected) in fetch.FILES.items():
        entry = digest((args.assets / name).read_bytes(), expected)
        entry.update(source=f"https://drive.google.com/file/d/{file_id}/view", license="UNKNOWN (assets)")
        manifest["mj_drive"][name] = entry
    checkpoint = torch.load(args.assets / "model_57000.pt", map_location="cpu", weights_only=True)
    manifest["pt_content"] = dict(keys=list(checkpoint), iteration=checkpoint["iter"],
                                  model={k: list(v.shape) for k, v in checkpoint["model_state_dict"].items()},
                                  discriminator={k: list(v.shape) for k, v in checkpoint["discriminator"].items()},
                                  normalizer_shapes={key: {k: list(v.shape) for k, v in checkpoint[key].items()}
                                                     for key in ("policy_normalizer_state_dict",
                                                                 "critic_normalizer_state_dict")},
                                  optimizer_state_entries=len(checkpoint["optimizer_state_dict"]["state"]),
                                  discriminator_optimizer_state_entries=len(checkpoint["discriminator_optimizer"]["state"]))
    sources = [
        ("project-instinct/InstinctLab", LAB, args.instinctlab, LAB_DIR + "/scripts/onnxer.py", "CC BY-NC 4.0"),
        ("project-instinct/InstinctLab", LAB, args.instinctlab, LAB_DIR + "/urdf/g1_29dof_torsoBase_popsicle_with_shoe.urdf", "CC BY-NC 4.0 repository"),
        ("project-instinct/InstinctMJ", MJ, args.instinctmj, MJ_DIR + "/mjcf/g1_29dof_torsoBase_popsicle_with_shoe.xml", "CC BY-NC 4.0 repository"),
    ]
    manifest["source_files"] = {}
    for repo, revision, base, name, license_name in sources:
        manifest["source_files"][name] = dict(source=f"https://github.com/{repo}/blob/{revision}/{name}",
                                              license=license_name, **digest((base / name).read_bytes()))
    manifest["source_files"]["g1_29dof.xml"] = dict(source=f"https://github.com/unitreerobotics/unitree_mujoco/blob/{UNITREE}/unitree_robots/g1/g1_29dof.xml",
                                                     license="BSD-3-Clause repository", **digest(args.unitree_xml.read_bytes()))
    if manifest["source_files"][LAB_DIR + "/scripts/onnxer.py"]["sha256"] != "111d8777abaaf6df4aff9bab41f939998107b0d6443d7278cadcf79b60cbd15c":
        raise ValueError("Unexpected author ONNX function")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-container", help="Optional SIM Docker container to identify the runtime")
    parser.add_argument("--mj-image", default="g1-jsj:instinctmj-6edbc19")
    for name in ("archive", "assets", "instinctlab", "instinctmj", "unitree_xml"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(parser.parse_args()), ensure_ascii=False, indent=2))
