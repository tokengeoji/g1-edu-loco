# Author: Codex
"""Local FSM readback and the stationary pose for the persistent MuJoCo session."""

import time

from g1_teleop.control import Controller, FSM_NAMES, GAIT_IDS, SPEED_LIMITS
from simulation.teleop.walk import PolicyVelocity


STANDBY = 502
STANDBY_LABEL = "시뮬레이터 기본 대기"
WALK_HINT = "보행은 8을 누른 뒤 4초 안에 Enter로 FSM 501을 선택하세요."


class SessionLocoClient(PolicyVelocity):
    """SDK-shaped target backed solely by the current local walking policy."""

    def __init__(self, clock):
        super().__init__(clock)
        self.fsm_id = STANDBY

    @property
    def label(self):
        return STANDBY_LABEL if self.fsm_id == STANDBY else FSM_NAMES[self.fsm_id]

    def GetFsmId(self):
        return 0, self.fsm_id

    def SetFsmId(self, value):
        if value not in (STANDBY, 4, *GAIT_IDS):
            raise ValueError(f"MuJoCo does not model FSM {value}")
        self.StopMove()
        if value != 500:  # Field readback stayed at the previous FSM after v.
            self.fsm_id = value
        return 0

    @property
    def applied_velocity(self):
        return self.velocity if self.fsm_id == 501 else (0., 0., 0.)

    def SetBalanceMode(self, value):
        if value != 0 or self.fsm_id not in (500, 501):
            raise ValueError("Only idle standing in FSM 500/501 is modeled.")
        return 0


class SessionController(Controller):
    def __init__(self, *, straight_speed=None, timed_velocity=False, clock=time.monotonic):
        super().__init__(SessionLocoClient(clock), straight_speed=straight_speed,
                         timed_velocity=timed_velocity, clock=clock)
        self.modes["b"] = ("fsm", STANDBY, f"{STANDBY_LABEL} · FSM {STANDBY}")
        self.confirmation = None

    @property
    def pending_key(self):
        return self._pending

    def _confirm(self, selected, cancel_requested):
        kind, value, label = self.modes[selected]
        if (kind == "balance" and value == 1) or (kind == "fsm" and value not in (4, STANDBY, *GAIT_IDS)):
            self.confirmation = "unsupported"
            return f"{label.split(' · ')[0]} 동작은 시뮬레이터에서 미지원 · 기존 FSM {self.client.fsm_id} 유지"
        result = super()._confirm(selected, cancel_requested)
        confirmed = (self.client.fsm_id == value if kind == "fsm" else self.client.fsm_id in (500, 501))
        self.confirmation = "confirmed" if confirmed else "blocked"
        return result

    def handle(self, key, **kwargs):
        self.confirmation = None
        if key in SPEED_LIMITS:
            # Preserve normal pending-selection cancellation on other input.
            if self._pending is not None:
                return super().handle(key, **kwargs)
            return "12관절 공개 정책은 실기체 Run 속도 상한 변경을 지원하지 않습니다."
        return super().handle(key, **kwargs)
