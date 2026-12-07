#!/usr/bin/env python3
# Author: Codex (IIC)
"""Create an editable MuJoCo scene from Unitree's installed G1 29-DoF assets."""

import argparse
import os
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terrain_scene import TERRAINS, course_boxes


ASSETS = Path("/opt/unitree_mujoco/unitree_robots/g1")
URDF = Path("/opt/unitree_rl_gym/resources/robots/g1_description/g1_29dof.urdf")
DEFAULT_SCENE = Path("/workspace/runs/g1-unitree-29/scene.xml")


def build_scene(terrain="flat"):
    # Expand the single upstream include so the editable scene is self-contained.
    model = ET.parse(ASSETS / "scene_29dof.xml")
    root = model.getroot()
    include = root.find("include")
    robot = ET.parse(ASSETS / include.attrib["file"]).getroot()
    root.remove(include)
    for section in robot:
        if section.tag in ("asset", "worldbody"):
            root.find(section.tag).extend(section)
        else:
            root.append(section)
    model.find("compiler").set("meshdir", str(ASSETS / "meshes"))
    # Each depth sample represents its pixel center for metric deprojection.
    ET.SubElement(model.find("visual"), "quality", offsamples="0")
    pelvis = model.find(".//body[@name='pelvis']")
    torso = pelvis.find(".//body[@name='torso_link']")

    # Reserve group 0 for the ground and experiment objects seen by LiDAR.
    # Group 1 is the upstream visual mesh. Put remaining robot geoms in 2.
    for geom in pelvis.iter("geom"):
        if geom.get("group", "0") == "0":
            geom.set("group", "2")

    urdf = ET.parse(URDF)

    def mount(joint_name):
        origin = urdf.find(f"joint[@name='{joint_name}']/origin")
        # Both pinned URDF mounts have only pitch, in radians, relative to torso.
        return ET.SubElement(torso, "frame", pos=origin.get("xyz"), euler=origin.get("rpy"))

    # URDF +X forward, +Y left, +Z up; MuJoCo looks along -Z.
    # RGB and depth use the same ideal pinhole projection in this experiment.
    ET.SubElement(mount("d435_joint"), "camera", name="front_rgbd", xyaxes="0 -1 0 0 0 1", fovy="58")
    ET.SubElement(mount("mid360_joint"), "site", name="mid360_link", size="0.001", rgba="0 0 0 0")

    # The Unitree scene already has a floor. Add only the experiment obstacles.
    worldbody = root.find("worldbody")
    boxes, _ = course_boxes(terrain)
    for box in boxes:
        attributes = {key: " ".join(map(str, value)) for key, value in box.items() if key != "name"}
        ET.SubElement(worldbody, "geom", name=box["name"], type="box", **attributes)
    return model


def ensure_scene(terrain="flat", output=None):
    if terrain not in TERRAINS:
        raise ValueError(f"Unknown terrain: {terrain}")
    if output is None:
        output = DEFAULT_SCENE if terrain == "flat" else DEFAULT_SCENE.with_name(f"{terrain}.xml")
    output = Path(output)
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        model = build_scene(terrain)
        # Concurrent viewer and recorder starts must see a complete scene.
        with tempfile.NamedTemporaryFile(dir=output.parent) as tmp:
            model.write(tmp, encoding="utf-8", xml_declaration=True)
            tmp.flush()
            try:
                os.link(tmp.name, output)
            except FileExistsError:
                pass
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--terrain", choices=TERRAINS, default="flat")
    args = parser.parse_args()
    print(ensure_scene(args.terrain, args.output))


if __name__ == "__main__":
    main()
