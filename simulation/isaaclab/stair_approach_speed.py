# Author: Codex (IIC)
"""Compare the first forward command amplitude in isolated frozen-mean Isaac evaluations."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from simulation.isaaclab.stair_command import FORWARD_INTERVALS, OPERATOR_CLOCK_PROTOCOL, operator_clock_command
from simulation.isaaclab.stair_course import CourseTracker


def first_burst_command(tick, speed):
    command = operator_clock_command(tick)
    start, stop = FORWARD_INTERVALS[0]
    if start <= tick < stop:
        command[0] = speed
    return command


class FirstBurstTracker(CourseTracker):
    """Use only this lane's elapsed physics clock and its preassigned speed."""
    def velocity_command(self, root_xyz):
        return first_burst_command(self.tick, self.course.speed_m_s)


def configure_courses(courses, speed):
    if speed not in (.25, .35, .50):
        raise ValueError("Expected 0.25, 0.35 or 0.50 m/s")
    for course in courses:
        if not course.safe_finish or course.command_protocol != OPERATOR_CLOCK_PROTOCOL:
            raise ValueError("Expected safe-ordered finish and the external operator clock")
        course.command_protocol = f"first-burst-{round(100*speed):03d}-operator-clock-v1"
        course.speed_m_s = speed


def run(args):
    import torch
    from simulation.isaaclab.stair_train import file_digest, replace_json
    from simulation.isaaclab.stair_width_evaluation import isolated_rollout

    if os.environ.get("G1_STAIR_SAFE_FINISH") != "1" or os.environ.get("G1_STAIR_COMMAND_PROTOCOL") != OPERATOR_CLOCK_PROTOCOL:
        raise ValueError("Set G1_STAIR_SAFE_FINISH=1 and G1_STAIR_COMMAND_PROTOCOL=operator-clock-v1 before launching")
    checkpoint = args.checkpoint.resolve(strict=True)
    digest = file_digest(checkpoint)
    if digest != args.sha256:
        raise ValueError("Frozen checkpoint digest mismatch")
    progress = torch.load(checkpoint, map_location="cpu", weights_only=True)["progress"]
    if (progress["initialization_mode"], progress["ppo_updates"], progress["command_protocol"]) != (
            "author-stair-onnx-finetune-v1", args.update, OPERATOR_CLOCK_PROTOCOL):
        raise ValueError("Unexpected PPO update or actor provenance")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    label = f"ppo-{args.update}-first-burst-{round(100*args.speed):03d}"
    reports, metadata = isolated_rollout(out, args.model, label, args.seed, "student_mean", 75,
                                        checkpoint, digest, first_burst_speed=args.speed)
    rec = metadata["episode_archive"]
    path = out / "partial-traces" / rec["receipt_path"]
    receipt = json.loads(path.read_text())
    if (file_digest(path) != rec["receipt_sha256"] or receipt["policy_mode"] != "student_mean"
            or receipt["checkpoint_sha256"] != digest or receipt["seed"] != args.seed or len(reports) != 75):
        raise ValueError("Evaluation receipt provenance mismatch")
    raw = path.parent / receipt["dataset"]["path"]
    if file_digest(raw) != receipt["dataset"]["sha256"]:
        raise ValueError("Raw archive digest mismatch")
    with np.load(raw, allow_pickle=False) as data:
        slots, ticks, commands = (data["action_" + k] for k in ("slot", "episode_tick", "command"))
        if not np.array_equal(data["action_raw_action"], data["action_behavior_mean"]):
            raise ValueError("Frozen replay contains a sampled or modified decision")
        body = data["action_body_history"].reshape(-1, 768)
        expected = np.asarray([first_burst_command(int(t), args.speed) for t in ticks], dtype=commands.dtype)
        # Latest 3-wide velocity command in the eight-sample term-major actor history.
        if not np.array_equal(expected, commands) or not np.array_equal(expected, body[:, 69:72]):
            raise ValueError("Raw commands or actual actor inputs disagree with the assigned first-burst speed")
        for lane in receipt["lanes"]:
            lane_ticks = ticks[slots == lane["slot"]]
            if not np.array_equal(lane_ticks, np.arange(lane["policy_steps"]) * 10):
                raise ValueError("Incomplete lane command history")
    replace_json(out/"verified.json", dict(ppo_update=args.update, checkpoint_sha256=digest, optimizer_steps=0,
                seed=args.seed, first_burst_speed_m_s=args.speed, actor_sha256=receipt["behavior_policy_sha256"],
                receipt=str(path), receipt_sha256=rec["receipt_sha256"], dataset_sha256=rec["dataset_sha256"],
                verified_action_rows=len(ticks), physical_envs=75, first_forward_ticks=FORWARD_INTERVALS[0],
                second_forward_ticks=FORWARD_INTERVALS[1], second_forward_m_s=.5, reset_profile="release",
                runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--update", required=True, type=int)
    parser.add_argument("--speed", required=True, choices=(.25, .35, .50), type=float)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=Path("/workspace/stair-model"))
    parser.add_argument("--seed", type=int, default=31001)
    run(parser.parse_args())
