# Author: Codex (IIC)
"""Reproducible external speed requests and optional sensor-conditioned stair entry."""
import numpy as np

from simulation.isaaclab.stair_straight_exposure import MODE as STRAIGHT_EXPOSURE, StraightOperator
from simulation.isaaclab.stair_command import FORWARD_INTERVALS, OPERATOR_ONLY_EVAL, OBSERVED_SWING_EVAL, PLANTED_RESTART_EVAL

RANDOM = "random-speed-v1"
ENTRY = "random-speed-entry-v1"
BOUNDED_ENTRY = "random-speed-entry-v2"
ORDINAL_ENTRY = "random-speed-entry-v3"
WAYPOINT_ENTRY = "random-speed-entry-v4"
REACQUIRE_ENTRY = "random-speed-entry-v5"
WAYPOINT_MODES = (WAYPOINT_ENTRY, REACQUIRE_ENTRY)
MODES = (RANDOM, ENTRY, BOUNDED_ENTRY, ORDINAL_ENTRY, *WAYPOINT_MODES)
TRANSITIONS = {(ENTRY, BOUNDED_ENTRY), (BOUNDED_ENTRY, ORDINAL_ENTRY), (ORDINAL_ENTRY, WAYPOINT_ENTRY),
               (ORDINAL_ENTRY, REACQUIRE_ENTRY), (WAYPOINT_ENTRY, REACQUIRE_ENTRY)}
WAYPOINT_HORIZONS_S = {"up": 18., "down": 18., "continuous": 30.}
# Speeds are drawn independently of terrain, including for the second forward interval.
SPEED_RANGE = (.25, .50)
HOLD_TICKS = 400
BLEND_TICKS = 250
PERIOD = HOLD_TICKS + BLEND_TICKS


class RandomSpeedSchedule:
    def __init__(self, count, seed, rollout, *, waypoints=False):
        if count <= 0 or seed < 0 or rollout < 0:
            raise ValueError("Invalid speed schedule identity")
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, rollout])))
        size = 2 + max(stop - start for start, stop in FORWARD_INTERVALS) // PERIOD
        self.targets = rng.uniform(*SPEED_RANGE, (count, len(FORWARD_INTERVALS), size)).astype(np.float32)
        self.intervals = FORWARD_INTERVALS
        if waypoints:
            # Preserve the original first-burst targets for paired comparisons.
            # Beyond that prefix draw independent continuation knots from the same RNG.
            self.intervals = ((500, 15000),)
            n = 2 + (self.intervals[0][1]-self.intervals[0][0]) // PERIOD
            tail = rng.uniform(*SPEED_RANGE, (count, 1, n-size)).astype(np.float32)
            self.targets = np.concatenate((self.targets[:, :1, :], tail), axis=2)
        self.count = count

    def requested(self, tick):
        command = np.zeros((self.count, 3), dtype=np.float32)
        for burst, (start, stop) in enumerate(self.intervals):
            if start <= tick < stop:
                knot, phase = divmod(tick - start, PERIOD)
                blend = max(0., (phase - HOLD_TICKS) / BLEND_TICKS)
                blend = blend * blend * (3. - 2. * blend)
                a, b = self.targets[:, burst, knot], self.targets[:, burst, knot + 1]
                command[:, 0] = a + (b - a) * blend
                break
        return command


def heading_curriculum_supported(mode):
    return mode in (ORDINAL_ENTRY, *WAYPOINT_MODES)


def milestone_command_spec(recorded, count):
    """Recover the input schedule from either a primary or a repeat receipt."""
    if recorded is None:
        return None
    identity = {"mode", "seed", "rollout"}
    diagnostics = {"speed_range_m_s", "hold_ticks", "blend_ticks", "targets_m_s", "phase_decisions"}
    if isinstance(recorded, dict) and "straight_exposure" in recorded:
        if recorded.get("mode") != REACQUIRE_ENTRY or recorded["straight_exposure"] != STRAIGHT_EXPOSURE:
            raise ValueError("Unknown recorded direct-command training mix")
        identity.add("straight_exposure")
        diagnostics.add("straight_operator")
    if (not isinstance(recorded, dict) or recorded.keys() not in (identity, identity | diagnostics)
            or recorded["mode"] not in MODES):
        raise ValueError("Unknown command schedule in the milestone receipt")
    spec = {key: recorded[key] for key in identity}
    if "targets_m_s" in recorded:
        schedule = RandomSpeedSchedule(count, spec["seed"], spec["rollout"], waypoints=spec["mode"] in WAYPOINT_MODES)
        if (recorded["speed_range_m_s"] != list(SPEED_RANGE)
                or recorded["hold_ticks"] != HOLD_TICKS or recorded["blend_ticks"] != BLEND_TICKS
                or not np.array_equal(recorded["targets_m_s"], schedule.targets)):
            raise ValueError("Recorded lane speeds differ from the milestone replay schedule")
        if "straight_exposure" in spec:
            operator = StraightOperator(schedule, spec["seed"], spec["rollout"])
            if recorded["straight_operator"] != operator.receipt():
                raise ValueError("Recorded straight-command assignments differ from the milestone replay")
    return spec


def relative_ankle_poses(state):
    import torch
    from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_mul

    # Translation and world yaw cancel before these values enter the supervisor.
    torso = state["torso_pose"]
    offsets = state["foot_pose"][:, :, :3] - torso[:, None, :3]
    flat_rot = torso[:, None, 3:].expand(-1, 2, -1).reshape(-1, 4)
    xyz = quat_apply_inverse(flat_rot, offsets.reshape(-1, 3)).reshape(-1, 2, 3)
    local_q = quat_mul(quat_conjugate(flat_rot), state["foot_pose"][:, :, 3:].reshape(-1, 4)).reshape(-1, 2, 4)
    return torch.cat((xyz, local_q), dim=-1).detach().cpu().numpy()


class EpisodeCommands:
    def __init__(self, count, camera_config, spec):
        keys = {"mode", "seed", "rollout"}
        mixed = "straight_exposure" in spec
        if mixed and (spec["straight_exposure"] != STRAIGHT_EXPOSURE or spec["mode"] != REACQUIRE_ENTRY):
            raise ValueError("The straight exposure mix requires the v5 recovery curriculum")
        if set(spec) != (keys | {"straight_exposure"} if mixed else keys) or spec["mode"] not in MODES:
            raise ValueError(f"Unknown command experiment {spec!r}")
        self.spec = dict(spec)
        self.schedule = RandomSpeedSchedule(count, spec["seed"], spec["rollout"], waypoints=spec["mode"] in WAYPOINT_MODES)
        self.operator_mix = StraightOperator(self.schedule, spec["seed"], spec["rollout"]) if mixed else None
        self.gate = None
        if spec["mode"] == ENTRY:
            from simulation.isaaclab.stair_entry_readiness import StairEntryReadiness
            self.gate = StairEntryReadiness(count, camera_config)
        elif spec["mode"] == BOUNDED_ENTRY:
            from simulation.isaaclab.stair_entry_readiness_v2 import BoundedStairEntryReadiness
            self.gate = BoundedStairEntryReadiness(count, camera_config)
        elif spec["mode"] == ORDINAL_ENTRY:
            from simulation.isaaclab.stair_entry_readiness_v3 import OrdinalStairEntryReadiness
            self.gate = OrdinalStairEntryReadiness(count, camera_config)
        elif spec["mode"] in WAYPOINT_MODES:
            from simulation.isaaclab.stair_entry_readiness_v4 import WaypointEntryReadiness
            self.gate = WaypointEntryReadiness(count, camera_config, recover_to_view=spec["mode"] == REACQUIRE_ENTRY)
        self.tick = None
        self.value = None
        self.nominal = None
        self.counts = [{} for _ in range(count)]

    def gated_indices(self, active):
        return np.flatnonzero(active if self.operator_mix is None else active & ~self.operator_mix.direct)

    def capture(self, tick, axial, state, active):
        if self.gate is not None:
            self.gate.active_indices = self.gated_indices(active)
            inputs = (tick, axial.detach().cpu().numpy(), state["torso_pose"][:, 3:].detach().cpu().numpy())
            if self.spec["mode"] in (ORDINAL_ENTRY, OPERATOR_ONLY_EVAL, *WAYPOINT_MODES, PLANTED_RESTART_EVAL, OBSERVED_SWING_EVAL):
                self.gate.capture(*inputs, relative_ankle_poses(state))
            else:
                self.gate.capture(*inputs)

    def command(self, env, gravity, angular):
        import torch

        if self.tick == env.tick:
            return self.value
        self.nominal = self.schedule.requested(env.tick)
        if self.operator_mix is not None:
            self.nominal[self.operator_mix.direct & self.operator_mix.hold(env.tick)] = 0.
        desired = self.nominal.copy()
        if self.gate is not None:
            self.gate.active_indices = self.gated_indices(env.active)
            desired = self.gate.command(env.tick, desired, gravity.cpu().numpy(), angular.cpu().numpy(),
                                        relative_ankle_poses(env.state))
            if self.operator_mix is not None:
                direct = self.operator_mix.direct & env.active
                desired[direct] = self.nominal[direct]
                for index in np.flatnonzero(direct):
                    self.gate.last[index] = dict(phase="straight_operator", stable_support_proxy=False,
                                                 reason="forward" if desired[index, 0] > 0. else "stand")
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
                    targets_m_s=self.schedule.targets.tolist(), phase_decisions=self.counts,
                    **({"straight_operator": self.operator_mix.receipt()} if self.operator_mix is not None else {}))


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
    if previous is not None and (previous["mode"], curriculum["mode"]) not in TRANSITIONS:
        raise ValueError("Unsupported curriculum transition")
    if progress["ppo_updates"] != curriculum["parent_update"] or file_digest(checkpoint) != curriculum["parent_sha256"]:
        raise ValueError("Command curriculum does not match the source checkpoint")
    return curriculum

def apply_pending_curriculum(output, progress, checkpoint, current, file_digest, replace_json):
    """Adopt a reviewed descendant only at its exact durable PPO boundary."""
    import json
    pending = output / "training-command-next.json"
    if not pending.exists():
        return current
    proposal = json.loads(pending.read_text())
    if (not current or current["mode"] == ENTRY or (current["mode"], proposal.get("mode")) not in TRANSITIONS
            or proposal.get("previous") != current or proposal.get("parent_update") != progress["ppo_updates"]):
        return current
    expected = dict(schema=1, previous=current, mode=proposal["mode"], parent_update=progress["ppo_updates"],
                    parent_sha256=file_digest(checkpoint))
    if proposal != expected:
        return current
    replace_json(output / "training-command-curriculum.json", expected)
    return expected
