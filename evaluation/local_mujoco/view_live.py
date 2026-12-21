#!/usr/bin/env python3
"""Real-time 3D MuJoCo live viewer for G1 stair RL policies using launch_passive.

Usage:
  python3 view_live.py --model public_stair --episode A_up_17x33_center
  python3 view_live.py --model gpu0_u100 --panel A --speed 1.0
  ./run_live.sh --model gpu1_u100 --panel B --speed 0.5
"""
import argparse
import json
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import random
import shutil
import sys
import threading
import time

HERE = Path(__file__).resolve().parent

DEFAULT_XML = Path("/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml")
DEFAULT_URDF = Path("/opt/unitree_rl_gym/resources/robots/g1_description/g1_29dof.urdf")

if __name__ == "__main__" and os.environ.get("G1_LIVE_IN_CONTAINER") != "1":
    try:
        import mujoco
        import onnxruntime
        import yaml
        native = DEFAULT_XML.is_file() and DEFAULT_URDF.is_file()
    except (ImportError, OSError):
        native = False
    if not native:
        wrapper = HERE / "run_live.sh"
        os.execve(str(wrapper), [str(wrapper), *sys.argv[1:]],
                  dict(os.environ, G1_LIVE_REQUIRE_DOCKER="1"))

import mujoco
import numpy as np

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from simulation.policy import rollout
from simulation.policy.descent import foot_geom_sides, loaded_contacts_with_pos

DEFAULT_MATRIX = HERE / "eval_matrix.json"
DEFAULT_CONFIG = Path("/workspace/simulation/vendor/hiking_stair")
EDGE_MARGIN_M = 0.015

PANEL_ALIASES = {
    "A": ("A",),
    "B": ("B",),
    "C-1": ("C-1",),
    "C1": ("C-1",),
    "C-2": ("C-2",),
    "C2": ("C-2",),
    "C": ("C-1", "C-2"),
    "ALL": ("A", "B", "C-1", "C-2"),
}


def _resolve_model_dir(model_arg):
    p = Path(model_arg).expanduser()
    if p.is_dir():
        return p.resolve(), p.name
    candidate = HERE / "models" / model_arg
    if candidate.is_dir():
        return candidate.resolve(), model_arg
    raise FileNotFoundError(f"Model directory not found: tried {p} and {candidate}")


def _select_episodes(matrix, episode_ids, panels):
    by_id = {e["episode_id"]: e for e in matrix["episodes"]}
    selected = []
    seen = set()
    if panels:
        wanted = set()
        for item in panels:
            key = item.strip().upper()
            if key not in PANEL_ALIASES:
                raise ValueError(f"Unknown panel {item!r}; valid: A, B, C-1, C-2, C, ALL")
            wanted.update(PANEL_ALIASES[key])
        for ep in matrix["episodes"]:
            if ep["panel"] in wanted and ep["episode_id"] not in seen:
                selected.append(ep)
                seen.add(ep["episode_id"])
    if episode_ids:
        for eid in episode_ids:
            if eid not in by_id:
                raise ValueError(f"Unknown episode_id: {eid!r}")
            if eid not in seen:
                selected.append(by_id[eid])
                seen.add(eid)
    return selected


def _quat_rotate(q_wxyz, pts):
    w = q_wxyz[0]
    qv = q_wxyz[1:4]
    t = 2.0 * np.cross(qv, pts)
    return pts + w * t + np.cross(qv, t)


class LiveEdgeAndFrictionMonitor:
    """Computes live 15 mm sole-footprint tread edge violations and effective friction at 500 Hz."""

    def __init__(self, robot):
        m = robot.model
        course = robot.truth
        terrain = course["terrain"]
        n_steps = int(course["step_count"])
        self.course = course
        self.floor = m.geom("iic_floor").id
        self.feet_bodies = robot.feet
        self.sides = foot_geom_sides(m, robot.feet)
        self.threshold_n = 0.10 * float(m.body_mass.sum()) * float(np.linalg.norm(m.opt.gravity))
        self.sole_ids = [
            np.flatnonzero((m.geom_bodyid == b) & ((m.geom_contype | m.geom_conaffinity) != 0))
            for b in robot.feet
        ]
        self.sole_local = [m.geom_pos[ids].copy() for ids in self.sole_ids]
        self.sole_rad = [m.geom_size[ids, 0].copy() for ids in self.sole_ids]
        self.tread_bounds = {}
        for i in range(m.ngeom):
            if m.geom_bodyid[i] != 0:
                continue
            name = m.geom(i).name or ""
            if not (name.startswith("iic_tread_") or name.startswith("iic_down_tread_")):
                continue
            pos = m.geom_pos[i]
            size = m.geom_size[i]
            x_front = float(pos[0] - size[0])
            x_back = float(pos[0] + size[0])
            y_min = float(pos[1] - size[1])
            y_max = float(pos[1] + size[1])
            if terrain in ("stairs", "stairs_down") and name == f"iic_tread_{n_steps}":
                x_back = float(course["landing_end_x_m"])
            elif terrain == "stairs_up_down" and name == f"iic_tread_{n_steps}":
                x_back = float(course["descent_start_x_m"])
            elif terrain == "stairs_up_down" and name == f"iic_down_tread_{n_steps}":
                x_back = float(course["landing_end_x_m"])
            self.tread_bounds[i] = (x_front, x_back, y_min, y_max)
        self.world_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] == 0}
        self.support_samples = 0
        self.edge_violations = 0
        self.last_edge_state = "NONE"
        self.last_friction = float(m.geom_friction[m.geom("iic_floor").id, 0])

    def observe(self, model, data):
        # Record effective friction on any active foot-terrain contact.
        for c in data.contact:
            if c.dist > 0:
                continue
            g0, g1 = int(c.geom[0]), int(c.geom[1])
            if (self.sides[g0] >= 0 and g1 in self.world_geoms) or (self.sides[g1] >= 0 and g0 in self.world_geoms):
                self.last_friction = float(c.friction[0])
                break

        # Accumulate upward normal force per (foot, tread geom).
        tread_loads = [{}, {}]
        for surface, foot, load, pos in loaded_contacts_with_pos(model, data, self.sides):
            # metrics.py excludes the first off-course floor contact from both counts.
            if surface == self.floor and (self.course["terrain"] != "stairs"
                    or abs(pos[1]) > self.course["width_m"] / 2
                    or not -1.0 <= pos[0] <= self.course["start_x_m"] + 0.01):
                self.last_edge_state = "-"
                return
            if surface in self.tread_bounds:
                tread_loads[foot][surface] = tread_loads[foot].get(surface, 0.0) + float(load)

        any_viol = False
        any_supp = False
        for foot in (0, 1):
            total = sum(tread_loads[foot].values())
            if total < self.threshold_n:
                continue
            any_supp = True
            self.support_samples += 1
            primary = max(tread_loads[foot].items(), key=lambda kv: kv[1])[0]
            x_front, x_back, y_min, y_max = self.tread_bounds[primary]
            body = self.feet_bodies[foot]
            pts_w = data.xpos[body][None, :] + _quat_rotate(data.xquat[body], self.sole_local[foot])
            rads = self.sole_rad[foot]
            viol = (
                float(np.min(pts_w[:, 0] - rads)) < x_front + EDGE_MARGIN_M
                or float(np.max(pts_w[:, 0] + rads)) > x_back - EDGE_MARGIN_M
                or float(np.min(pts_w[:, 1] - rads)) < y_min + EDGE_MARGIN_M
                or float(np.max(pts_w[:, 1] + rads)) > y_max - EDGE_MARGIN_M
            )
            if viol:
                self.edge_violations += 1
                any_viol = True
        if any_supp:
            self.last_edge_state = "VIOL" if any_viol else "OK"
        else:
            self.last_edge_state = "-"

    @property
    def edge_rate_str(self):
        if self.support_samples == 0:
            return "NA"
        return f"{100.0 * self.edge_violations / self.support_samples:5.1f}%"


def _join_viewer_thread():
    import mujoco.viewer

    for thread in threading.enumerate():
        if getattr(thread, "_target", None) is mujoco.viewer._launch_internal:
            thread.join(timeout=3.0)


def run_live_episode(ep, model_dir, model_name, *, xml, config, speed_mult, start_paused, track_cam, hold_end_s, headless_smoke):
    random.seed(int(ep["seed"]))
    np.random.seed(int(ep["seed"]))

    policy = rollout.StairPolicy(model_dir, config_path=config, verify_public_sha256=False)
    terrain_settings = dict(
        step_height=float(ep["step_height_m"]),
        step_depth=float(ep["step_depth_m"]),
        steps=int(ep["steps_per_flight"]),
        approach_m=float(ep["approach_m"]),
    )
    hold_s = float(ep["landing_hold_s"])
    robot = rollout.VirtualG1(
        xml,
        ep["terrain"],
        policy.cfg,
        terrain_settings,
        initial_y_m=float(ep["initial_y_m"]),
        initial_yaw_deg=float(ep["initial_yaw_deg"]),
        initial_knee_offset_rad=float(ep["initial_knee_offset_rad"]),
        terrain_friction=float(ep["terrain_friction"]),
        depth_delay_exposures=int(ep["depth_delay_exposures"]),
        landing_hold_s=hold_s,
    )
    policy.delay_ticks = int(ep.get("depth_delay_ticks", 0))
    if robot.continuous is not None:
        robot.continuous.required_stop_steps = math.ceil(hold_s / robot.model.opt.timestep)
    monitor = LiveEdgeAndFrictionMonitor(robot)
    data = robot.data
    truth = robot.truth

    keys = SimpleQueue()
    state = {
        "paused": bool(start_paused),
        "speed": float(speed_mult),
        "track": bool(track_cam),
        "next_ep": False,
        "quit": False,
    }

    def on_key(keycode):
        keys.put(int(keycode))

    def drain_keys():
        while True:
            try:
                k = keys.get_nowait()
            except Empty:
                break
            if k == 32:  # Space
                state["paused"] = not state["paused"]
            elif k in (81, 256):  # Q / Esc
                state["quit"] = True
            elif k == 78:  # N -> next episode
                state["next_ep"] = True
            elif k == 84:  # T -> toggle tracking
                state["track"] = not state["track"]
            elif k == 91:  # [ -> slower
                state["speed"] = max(0.125, (state["speed"] or 1.0) * 0.5)
            elif k == 93:  # ] -> faster
                state["speed"] = min(8.0, (state["speed"] or 1.0) * 2.0)

    print(
        f"\n=== Live 3D | model={model_name} | {ep['episode_id']} (Panel {ep['panel']}, "
        f"{ep['course']} {ep['step_height_cm']}x{ep['step_depth_cm']}cm, {ep['perturbation']}, "
        f"mu={ep['terrain_friction']}, d30={ep['depth_delay_exposures']}) ===",
        flush=True,
    )
    print("Controls: Mouse=회전/이동/줌 | Space=일시정지 | [ / ]=배속 | T=카메라추적 | N=다음에피소드 | Q=종료", flush=True)

    viewer = None
    if not headless_smoke:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(
            robot.model,
            robot.data,
            key_callback=on_key,
            show_left_ui=False,
            show_right_ui=False,
        )
        with viewer.lock():
            torso = data.xpos[robot.torso]
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.azimuth = 110.0 if ep["course"] == "down" else 70.0
            viewer.cam.elevation = -18.0
            viewer.cam.distance = 2.68
            viewer.cam.lookat[:] = [torso[0] + 0.27, 0.5 * torso[1], max(0.54, torso[2] - 0.16)]

    outcome = "time_limit"
    landing_time = None
    stable_time = 0.0
    last_contact = [-math.inf, -math.inf]
    expected_steps = int(ep["expected_steps"])
    seconds_limit = float(ep["seconds"])
    twist = np.empty(6)

    def current_passed():
        if robot.continuous is not None:
            return robot.continuous.ascent.ordered_levels + robot.continuous.descent.ordered_levels
        if robot.descent is not None:
            return robot.descent.ordered_levels
        if robot.ascent is not None:
            return robot.ascent.ordered_levels
        return 0

    def print_status(cmd_vx, tag):
        mujoco.mj_objectVelocity(robot.model, data, mujoco.mjtObj.mjOBJ_XBODY, robot.torso, twist, 0)
        v3 = float(np.linalg.norm(twist[3:6]))
        hold_cur = robot.strict_hold.consecutive if robot.strict_hold is not None else 0
        hold_req = robot.strict_hold.required_steps if robot.strict_hold is not None else 500
        hold_max = robot.strict_hold.max_consecutive if robot.strict_hold is not None else 0
        if robot.strict_hold is not None and robot.strict_hold.completed:
            hold_str = f"DONE({hold_cur}/{hold_req})"
        elif landing_time is not None:
            hold_str = f"HOLD({hold_cur}/{hold_req},max={hold_max})"
        else:
            hold_str = f"WAIT({hold_cur}/{hold_req})"
        spd_lbl = f"x{state['speed']:g}" if state["speed"] > 0 else "MAX"
        line = (
            f"\r[{ep['episode_id']} | {model_name}] "
            f"t={data.time:05.2f}/{seconds_limit:05.2f}s | "
            f"v={v3:4.2f}m/s(cmd={cmd_vx:.2f}) | "
            f"mu={monitor.last_friction:.2f} | "
            f"steps={current_passed()}/{expected_steps} | "
            f"edge={monitor.last_edge_state}({monitor.edge_rate_str}) | "
            f"stop={hold_str} | {spd_lbl} [{tag}]\033[K"
        )
        width = shutil.get_terminal_size((180, 24)).columns
        if len(line) >= width:
            line = (f"\rt={data.time:.2f}s v={v3:.2f}m/s mu={monitor.last_friction:.2f} "
                    f"edge={monitor.last_edge_state}/{monitor.edge_rate_str.strip()} "
                    f"stop={hold_str.split('(')[0]}:{hold_cur} {spd_lbl} {tag}")
            line = line[:width] + "\033[K"
        sys.stdout.write(line)
        sys.stdout.flush()

    def after_substep():
        monitor.observe(robot.model, data)
        return False

    try:
        cmd_vx = 0.0
        next_tick = time.monotonic()
        total_ticks = math.ceil(seconds_limit / 0.02)
        for tick in range(total_ticks):
            while True:
                drain_keys()
                if state["quit"] or state["next_ep"] or (viewer is not None and not viewer.is_running()):
                    outcome = "viewer_closed" if not state["next_ep"] else "skipped"
                    break
                if not state["paused"]:
                    break
                print_status(cmd_vx, "PAUSED")
                if viewer is not None:
                    viewer.sync()
                time.sleep(0.03)
                next_tick = time.monotonic()
            if outcome in ("viewer_closed", "skipped"):
                break

            cmd_vx = float(ep["speed_m_s"]) if (tick * 0.02 >= 1.0 and landing_time is None) else 0.0
            target, _ = robot.observe(policy, np.array([cmd_vx, 0.0, 0.0]))
            if robot.continuous is not None:
                robot.continuous.stop_commanded = landing_time is not None and cmd_vx == 0.0
            if robot.strict_hold is not None:
                robot.strict_hold.stop_commanded = landing_time is not None and cmd_vx == 0.0

            if viewer is not None:
                with viewer.lock():
                    within_limits = robot.step(target, after_accepted_substep=after_substep)
                    if state["track"]:
                        torso = data.xpos[robot.torso]
                        viewer.cam.lookat[:] = [torso[0] + 0.27, 0.5 * torso[1], max(0.54, torso[2] - 0.16)]
                viewer.sync()
            else:
                within_limits = robot.step(target, after_accepted_substep=after_substep)

            x, y, z = map(float, data.xpos[robot.torso])
            upright = float(data.xmat[robot.torso].reshape(3, 3)[2, 2])
            for side in robot.landing_feet():
                last_contact[side] = data.time

            print_status(cmd_vx, "RUN")

            if not within_limits:
                outcome = "hardware_limit"
                break
            support_z = 0.0
            if robot.ascent is not None and robot.ascent.floor_contact_s is not None:
                outcome = "course_exit"
                break
            if robot.descent is not None:
                if robot.descent.floor_contact_s is not None:
                    outcome = "course_exit"
                    break
                support_z = rollout.descent_height_at(truth, x, y)
            if robot.continuous is not None:
                if robot.continuous.floor_contact_s is not None:
                    outcome = "course_exit"
                    break
                support_z = rollout.continuous_height_at(truth, x, y)
            if not np.isfinite(data.qpos).all() or z < support_z + 0.40 or upright < 0.50:
                outcome = "fall"
                break

            on_top = (
                truth["finish_x_m"] <= x <= truth["landing_end_x_m"]
                and abs(y) < truth["width_m"] / 2.0
                and upright > 0.8
                and z > truth["landing_z_m"] + 0.5
                and data.time - min(last_contact) < 0.5
            )
            stable_time = stable_time + 0.02 if on_top else 0.0
            if stable_time >= 0.25 and landing_time is None:
                landing_time = float(data.time)

            if robot.strict_hold is not None and robot.strict_hold.completed and (robot.continuous is None or robot.continuous.stabilized):
                if current_passed() == expected_steps and (robot.continuous is None or robot.continuous.upper_crossed_s is not None):
                    outcome = "complete"
                else:
                    outcome = "deadline"
                break

            if not headless_smoke and state["speed"] > 0:
                next_tick = max(next_tick + 0.02 / state["speed"], time.monotonic() - 0.05)
                rem = next_tick - time.monotonic()
                if rem > 0:
                    time.sleep(rem)

        if outcome == "time_limit":
            outcome = "deadline"

        print_status(cmd_vx, outcome.upper())
        sys.stdout.write("\n")
        sys.stdout.flush()

        # Hold final frame briefly in viewer mode so the user can inspect the terminal pose.
        if viewer is not None and outcome not in ("viewer_closed", "skipped") and hold_end_s > 0:
            deadline = time.monotonic() + hold_end_s
            while time.monotonic() < deadline and viewer.is_running():
                drain_keys()
                if state["quit"] or state["next_ep"]:
                    break
                viewer.sync()
                time.sleep(0.03)
    finally:
        if viewer is not None:
            viewer.close()
            _join_viewer_thread()

    return {
        "episode_id": ep["episode_id"],
        "outcome": outcome,
        "sim_time_s": round(float(data.time), 3),
        "passed_steps": current_passed(),
        "expected_steps": expected_steps,
        "edge_violation_rate": (
            monitor.edge_violations / monitor.support_samples if monitor.support_samples > 0 else None
        ),
        "last_friction": monitor.last_friction,
        "strict_hold_ticks": robot.strict_hold.max_consecutive if robot.strict_hold is not None else 0,
        "quit": state["quit"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="model name under ./models/ or path to model directory")
    parser.add_argument("--episode", nargs="*", help="episode_id(s) from eval_matrix.json")
    parser.add_argument("--panel", nargs="*", help="panel(s) to play sequentially (A, B, C-1, C-2, C, ALL)")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier (1.0=realtime, 0.5=slow, 2.0=fast, 0=max)")
    parser.add_argument("--paused", action="store_true", help="start paused (press Space to play)")
    parser.add_argument("--no-track", action="store_true", help="disable automatic torso camera tracking")
    parser.add_argument("--hold-end-s", type=float, default=1.5, help="seconds to hold final pose between episodes")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--headless-smoke", action="store_true", help="run without X11 viewer window for automated testing")
    args = parser.parse_args()

    if not args.episode and not args.panel:
        parser.error("Specify at least one of --episode or --panel")
    if not math.isfinite(args.speed) or args.speed < 0:
        parser.error("--speed must be finite and >= 0")

    if args.headless_smoke and args.paused:
        parser.error("--paused requires an interactive window")
    if not args.headless_smoke:
        # Fail early instead of waiting forever on the passive viewer's GUI thread.
        import glfw
        if not glfw.init():
            parser.error("GLFW could not open the X11 display. Check DISPLAY and XAUTHORITY.")
        # launch_passive reuses this GLFW instance and registers its own cleanup.
    model_dir, model_name = _resolve_model_dir(args.model)
    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    episodes = _select_episodes(matrix, args.episode, args.panel)
    if not episodes:
        parser.error("No matching episodes found")

    for ep in episodes:
        res = run_live_episode(
            ep,
            model_dir,
            model_name,
            xml=args.xml,
            config=args.config,
            speed_mult=args.speed,
            start_paused=args.paused,
            track_cam=not args.no_track,
            hold_end_s=args.hold_end_s,
            headless_smoke=args.headless_smoke,
        )
        if res["quit"] or res["outcome"] == "viewer_closed":
            break


if __name__ == "__main__":
    main()
