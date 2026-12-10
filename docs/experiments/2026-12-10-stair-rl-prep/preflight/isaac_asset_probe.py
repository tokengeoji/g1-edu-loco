# Author: Codex (IIC)
"""Initialize one Unitree 29-axis PhysX asset and inventory its actual axes and limits."""
import argparse
import csv
from importlib import metadata
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="new JSON result path")
    p.add_argument("--usd", type=Path, help="local root USD with its Unitree companion layers")
    try:
        from isaaclab.app import AppLauncher
    except ImportError:
        args, _ = p.parse_known_args()
        with args.output.open("x") as out:
            json.dump({"status": "BLOCKED", "phase": "import_isaaclab_app", "simulation_steps_requested": 0}, out)
            out.write("\n")
        return 2

    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output file")
    result = {"status": "BLOCKED", "phase": "launch", "simulation_steps_requested": 0}
    app = None
    try:
        launcher = AppLauncher(args)
        app = launcher.app
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation
        from unitree_rl_lab.assets.robots.unitree import UNITREE_G1_29DOF_CFG
        import torch

        result.update(phase="load_unitree_asset", python=sys.version.split()[0], torch=str(torch.__version__),
                      device=str(args.device), gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
        for package in ("isaaclab", "isaacsim", "unitree_rl_lab"):
            try:
                result[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                result[package] = None
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.002, device=args.device))
        cfg = UNITREE_G1_29DOF_CFG.replace(prim_path="/World/Robot")
        if args.usd is not None:
            cfg.spawn = cfg.spawn.replace(usd_path=str(args.usd.resolve(strict=True)))
        robot = Articulation(cfg)
        result["asset"] = str(getattr(cfg.spawn, "usd_path", None))
        sim.reset()
        result["phase"] = "read_articulation"
        names = list(robot.joint_names)
        table = Path(__file__).resolve().parents[2] / "2026-12-09-hiking-reproduction/hardware-capability.csv"
        with table.open() as f:
            contract = {r["item"]: r for r in csv.DictReader(f) if r["category"] == "joint"}
        if len(names) != 29 or set(names) != set(contract):
            raise ValueError(f"Expected 29 named joints, missing={sorted(set(contract)-set(names))}, "
                             f"extra={sorted(set(names)-set(contract))}")
        body_names = list(robot.body_names)
        links = ("torso_link", "left_ankle_roll_link", "right_ankle_roll_link")
        for link in links:
            if body_names.count(link) != 1:
                raise ValueError(f"Expected one articulation body named {link!r}, got {body_names}")
        result["named_body_indices"] = {link: body_names.index(link) for link in links}
        data = robot.data
        axes = []
        for i, name in enumerate(names):
            lab = contract[name]
            bounds = data.joint_pos_limits[0, i].tolist()
            q = float(data.joint_pos[0, i].item())
            axes.append(dict(name=name, isaac_index=i, actor_index=int(lab["actor_index"]), q_now_rad=q,
                             configured_default_rad=float(data.default_joint_pos[0, i].item()),
                             isaac_bounds_rad=bounds, speed_cap_rad_s=float(data.joint_vel_limits[0,i].item()),
                             effort_cap_nm=float(data.joint_effort_limits[0,i].item()),
                             kp=float(data.joint_stiffness[0,i].item()), kd=float(data.joint_damping[0,i].item()),
                             lab_bounds_rad=[float(lab["lower_rad"]), float(lab["upper_rad"])],
                             lab_default_mj_rad=float(lab["q_default_mj_rad"])))
        result.update(status="ASSET_INVENTORIED", phase="done", joints=axes)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with args.output.open("x") as out:
            json.dump(result, out, indent=2, allow_nan=False)
            out.write("\n")
        if app is not None:
            app.close()
    return 0 if result["status"] == "ASSET_INVENTORIED" else 2


if __name__ == "__main__":
    sys.exit(main())
