# Author: Codex (IIC)
"""Offline load transfer experiment. The PC2 motor worker does not instantiate this controller."""
import numpy as np

if __package__:
    from .pc2_stairs import StairController
else:
    from pc2_stairs import StairController


class EntryReplay(StairController):
    """Replay the same 29-axis controller starting from the estimated standing load."""

    PERIODS = 80  # 0.4 seconds of successful 200 Hz writes.

    def __init__(self, policy, history):
        super().__init__(policy)
        # Last six pre-request observations at 50 Hz in SDK order.
        samples = np.asarray(history, dtype=float)
        if samples.shape != (6, 3, 29) or not np.isfinite(samples).all():
            raise ValueError("인계 전 6개 관절 상태 필요")
        q, dq, tau = np.median(samples, axis=0)[:, policy.sdk]
        self.reference = q + (tau + policy.kd*dq)/policy.kp
        self._validate(q, dq, self.reference)
        self.writes = 0

    def _frame(self, x, v, target, dt):
        if self.writes >= self.PERIODS:
            return super()._frame(x, v, target, dt)
        # Do not conceal a rejected B0 destination by blending it.
        self._validate(x, v, target)
        weight = (self.writes+1)/self.PERIODS
        frame = super()._frame(x, v, (1.-weight)*self.reference + weight*target, dt)
        # Repeated motor ticks must use the original destination, not blend twice.
        self.pending = target
        return frame

    def accept(self, frame, command, *, decision):
        super().accept(frame, command, decision=decision)
        self.writes += 1
