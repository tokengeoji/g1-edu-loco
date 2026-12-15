"""Apply the visual waypoint operator after the v3 entry gate in a frozen experiment."""
import numpy as np

from simulation.isaaclab.stair_command import OPERATOR_ONLY_EVAL
from simulation.isaaclab.stair_entry_readiness_v4 import FootOdometry, apply_waypoint
from simulation.isaaclab.stair_random_command import (
    EpisodeCommands, ORDINAL_ENTRY, RandomSpeedSchedule, relative_ankle_poses,
)


class WaypointOperator:
    def __init__(self, count):
        self.odometry = [FootOdometry() for _ in range(count)]
        self.origin = np.full(count, np.nan)
        self.waypoint = np.zeros(count, int)
        self.dwell_start = [None] * count
        self.continuation_frames = np.zeros(count, int)
        self.continuation_frame_tick = np.full(count, -1, int)
        self.reason = ["gate_command"] * count

    def apply(self, tick, gate, commands, feet, gravity, angular):
        issued = commands.copy()
        for i in gate.active_indices:
            self.reason[i] = "gate_command"
            odom = self.odometry[i]
            local_pose_valid = odom.update(feet[i], gravity[i], angular[i])
            fresh = local_pose_valid and gate.valid_frame[i] and 0 <= tick - gate.frame_tick <= 25
            if gate.phase[i] == "step" and gate.tread[i] is not None and not np.isfinite(self.origin[i]):
                self.origin[i] = odom.distance + gate.tread[i].front * np.cos(odom.yaw)
            if gate.phase[i] == "traverse" and np.isfinite(self.origin[i]):
                reason = apply_waypoint(self, gate, i, tick, fresh, issued[i])
                if reason is not None:
                    self.reason[i] = reason
        return issued


class OrdinalWaypointCommands(EpisodeCommands):
    def __init__(self, count, camera, spec):
        if spec["mode"] != OPERATOR_ONLY_EVAL:
            raise ValueError("Unexpected operator-only experiment")
        super().__init__(count, camera, {**spec, "mode": ORDINAL_ENTRY})
        self.spec = dict(spec)
        self.schedule = RandomSpeedSchedule(count, spec["seed"], spec["rollout"], waypoints=True)
        self.operator = WaypointOperator(count)
        self.pre_operator = None

    def command(self, env, gravity, angular):
        import torch

        if self.tick == env.tick:
            return self.value
        gate_value = super().command(env, gravity, angular)
        self.pre_operator = gate_value.detach().cpu().numpy().copy()
        issued = self.operator.apply(env.tick, self.gate, self.pre_operator, relative_ankle_poses(env.state),
                                     gravity.cpu().numpy(), angular.cpu().numpy())
        self.value = torch.as_tensor(issued, dtype=gravity.dtype, device=gravity.device)
        return self.value
