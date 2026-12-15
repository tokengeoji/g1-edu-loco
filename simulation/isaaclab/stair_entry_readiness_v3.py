# Author: Codex (IIC)
"""Register later visible lips to the measured first target during descent."""
import numpy as np

from simulation.isaaclab.stair_entry_descent_map_probe import OpticalMapProbe
from simulation.isaaclab.stair_entry_readiness_v2 import BoundedStairEntryReadiness


class OrdinalStairEntryReadiness(BoundedStairEntryReadiness):
    def __init__(self, count, camera):
        super().__init__(count, camera)
        self.optical = [OpticalMapProbe() for _ in range(count)]

    def capture(self, tick, axial_numpy, torso_quaternion_wxyz_numpy, foot_relative_torso_numpy):
        if tick == self.frame_tick:
            return
        feet = np.asarray(foot_relative_torso_numpy)
        if feet.shape != (self.count, 2, 7):
            raise ValueError("Require both calibrated ankle-roll poses at the stereo exposure")
        super().capture(tick, axial_numpy, torso_quaternion_wxyz_numpy)
        for i in self.active_indices:
            target = self.tread[i]
            if target is None or target.rise >= 0 or self.phase[i] != "step":
                continue
            tracker = self.optical[i]
            tracker.capture(self, axial_numpy[i], torso_quaternion_wxyz_numpy[i], slot=i)
            if tracker.readback is None or (tracker.last_foot_tick is not None and tick-tracker.last_foot_tick > 20):
                # A skipped/ambiguous association breaks the airborne-to-landing sequence.
                tracker.clear_foot_sequence()
            if not np.isfinite(feet[i]).all() or not self.valid_frame[i]:
                tracker.readback = None
            tracker.optical_foot_samples(feet[i], torso_quaternion_wxyz_numpy[i], tick)

    def _decision(self, i, tick, request, gravity, angular, feet):
        before = self.phase[i]
        cmd = super()._decision(i, tick, request, gravity, angular, feet)
        target = self.tread[i]
        if before != "step" or target is None or target.rise >= 0:
            return cmd
        detail = self.last[i]
        if self.phase[i] == "traverse":
            self.phase[i] = "step"
            detail.update(phase="step", reason="await_registered_descent_support")
            cmd[0] = 0.
        tracker = self.optical[i]
        if feet.shape != (2, 7) or not np.isfinite(feet).all():
            tracker.clear_foot_sequence()
            self.phase[i] = "step"
            detail.update(phase="step", reason="unavailable_sole_pose", forward_vx_m_s=0.)
            return np.zeros_like(cmd)
        obs = tracker.readback
        credible = (obs is not None and tracker.last_foot_tick is not None and 0 <= tick-tracker.last_foot_tick <= 20
                    and self.valid_frame[i] and request[0] > 0 and -gravity[2] >= .94
                    and np.isfinite(angular).all() and np.linalg.norm(angular[:2]) < 1.7)
        candidates = np.flatnonzero(tracker.consecutive >= 3) if credible else []
        if len(candidates):
            side = int(candidates[0])
            self.swing[i] = side
            self.phase[i] = "traverse"
            detail.update(phase="traverse", reason="registered_descent_first_support_proxy", swing_foot=side,
                          toe_clearance_m=float(tracker.toe_gap[side]), first_tread_front_m=obs["front"],
                          first_tread_back_m=obs["back"], first_tread_target_z_m=obs["z"],
                          target_last_optical_tick=int(obs["capture_tick"]), observed_lip=int(obs["ordinal"]))
        detail["forward_vx_m_s"] = float(cmd[0])
        return cmd
