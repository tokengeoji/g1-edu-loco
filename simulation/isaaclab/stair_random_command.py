# Author: Codex (IIC)
"""Reproducible external speed requests and optional sensor-conditioned stair entry."""
import numpy as np

from simulation.isaaclab.stair_command import FORWARD_INTERVALS

RANDOM = "random-speed-v1"
ENTRY = "random-speed-entry-v1"
BOUNDED_ENTRY = "random-speed-entry-v2"
MODES = (RANDOM, ENTRY, BOUNDED_ENTRY)
# Speeds are drawn independently of terrain, including for the second forward interval.
SPEED_RANGE = (.25, .50)
HOLD_TICKS = 400
BLEND_TICKS = 250
PERIOD = HOLD_TICKS + BLEND_TICKS


class RandomSpeedSchedule:
    def __init__(self, count, seed, rollout):
        if count <= 0 or seed < 0 or rollout < 0:
            raise ValueError("Invalid speed schedule identity")
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, rollout])))
        size = 2 + max(stop - start for start, stop in FORWARD_INTERVALS) // PERIOD
        self.targets = rng.uniform(*SPEED_RANGE, (count, len(FORWARD_INTERVALS), size)).astype(np.float32)
        self.count = count

    def requested(self, tick):
        command = np.zeros((self.count, 3), dtype=np.float32)
        for burst, (start, stop) in enumerate(FORWARD_INTERVALS):
            if start <= tick < stop:
                knot, phase = divmod(tick - start, PERIOD)
                blend = max(0., (phase - HOLD_TICKS) / BLEND_TICKS)
                blend = blend * blend * (3. - 2. * blend)
                a, b = self.targets[:, burst, knot], self.targets[:, burst, knot + 1]
                command[:, 0] = a + (b - a) * blend
                break
        return command


class EpisodeCommands:
    def __init__(self, count, camera_config, spec):
        if set(spec) != {"mode", "seed", "rollout"} or spec["mode"] not in MODES:
            raise ValueError(f"Unknown command experiment {spec!r}")
        self.spec = dict(spec)
        self.schedule = RandomSpeedSchedule(count, spec["seed"], spec["rollout"])
        self.gate = None
        if spec["mode"] == ENTRY:
            from simulation.isaaclab.stair_entry_readiness import StairEntryReadiness
            self.gate = StairEntryReadiness(count, camera_config)
        elif spec["mode"] == BOUNDED_ENTRY:
            from simulation.isaaclab.stair_entry_readiness_v2 import BoundedStairEntryReadiness
            self.gate = BoundedStairEntryReadiness(count, camera_config)
        self.tick = None
        self.value = None
        self.nominal = None
        self.counts = [{} for _ in range(count)]

    def capture(self, tick, axial, quat, active):
        if self.gate is not None:
            self.gate.active_indices = np.flatnonzero(active)
            self.gate.capture(tick, axial.detach().cpu().numpy(), quat.detach().cpu().numpy())

    def command(self, env, gravity, angular):
        import torch
        from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_mul

        if self.tick == env.tick:
            return self.value
        self.nominal = self.schedule.requested(env.tick)
        desired = self.nominal.copy()
        if self.gate is not None:
            state = env.state
            # Only relative link kinematics leave this adapter. Translation and world yaw cancel.
            torso = state["torso_pose"]
            offsets = state["foot_pose"][:, :, :3] - torso[:, None, :3]
            rotation = torso[:, None, 3:].expand(-1, 2, -1)
            flat_rot = rotation.reshape(-1, 4)
            xyz = quat_apply_inverse(flat_rot, offsets.reshape(-1, 3)).reshape(-1, 2, 3)
            local_q = quat_mul(quat_conjugate(flat_rot), state["foot_pose"][:, :, 3:].reshape(-1, 4)).reshape(-1, 2, 4)
            feet = torch.cat((xyz, local_q), dim=-1)
            self.gate.active_indices = np.flatnonzero(env.active)
            desired = self.gate.command(env.tick, desired, gravity.cpu().numpy(), angular.cpu().numpy(), feet.cpu().numpy())
            if desired.shape != self.nominal.shape or not np.isfinite(desired[env.active]).all():
                raise ValueError("Invalid readiness command")
            for index in np.flatnonzero(env.active):
                key = str(self.gate.last[index]["phase"])
                counts = self.counts[index]
                counts[key] = counts.get(key, 0) + 1
        desired = np.where(env.active[:, None], desired, 0.)
        self.value = torch.as_tensor(desired, dtype=gravity.dtype, device=gravity.device)
        self.tick = env.tick
        return self.value

    def metadata(self):
        return dict(**self.spec, speed_range_m_s=list(SPEED_RANGE), hold_ticks=HOLD_TICKS, blend_ticks=BLEND_TICKS,
                    targets_m_s=self.schedule.targets.tolist(), phase_decisions=self.counts)


def load_curriculum(output, progress, checkpoint, file_digest):
    import json

    activation = output / "training-command-curriculum.json"
    previous = progress.get("training_command_curriculum")
    if not activation.exists():
        if previous is not None:
            raise ValueError("Missing the command curriculum recorded in the checkpoint")
        return None
    curriculum = json.loads(activation.read_text())
    fields = {"schema", "mode", "parent_update", "parent_sha256"}
    if (set(curriculum) not in (fields, fields | {"previous"}) or curriculum["schema"] != 1
            or curriculum["mode"] not in MODES or curriculum["parent_update"] < 0):
        raise ValueError("Invalid command curriculum activation")
    if previous == curriculum:
        return curriculum
    if previous != curriculum.get("previous"):
        raise ValueError("Curriculum differs from the resumed policy")
    if previous is not None and (previous["mode"], curriculum["mode"]) != (ENTRY, BOUNDED_ENTRY):
        raise ValueError("Unsupported curriculum transition")
    if progress["ppo_updates"] != curriculum["parent_update"] or file_digest(checkpoint) != curriculum["parent_sha256"]:
        raise ValueError("Command curriculum does not match the source checkpoint")
    return curriculum
