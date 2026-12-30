# Author: Codex (IIC)
"""Single ascent attempt. Only reduces B0 velocity intent, never sets a joint target."""
from .sole_geometry import soles


class SingleStep:
    # Experimental geometry tolerances in metres. No load or absolute pose sensor.
    LEVEL = .025
    ALIGNED = .09
    LEAD = .12
    DWELL_NS = 50_000_000

    def __init__(self, rise_cm):
        if not 10 <= rise_cm <= 20:
            raise ValueError("실측 단높이 10~20 cm 필요")
        self.rise = rise_cm / 100.
        self.phase = "waiting"
        self.level_since = self.split = self.lead = None
        self.note = "정지 확인 중"

    def start(self):
        if self.phase != "ready":
            return False
        self.phase = "climb"
        self.level_since = self.split = self.lead = None
        self.note = "한 단 시도 중"
        return True

    def cancel(self, reason):
        self.phase = "waiting"
        self.note = reason + " · 한 단 미확인 · 속도 0 요청"
        self.level_since = self.split = self.lead = None

    def observe(self, stamp, q, quat, stationary):
        """Use LowState receive time. Re-reading a sample never adds dwell."""
        try:
            feet = soles(q, quat)
        except ValueError:
            self.cancel("발 위치 계산 불가")
            return
        dx = feet[0][0] - feet[1][0]
        dz = feet[0][1] - feet[1][1]
        if self.phase == "climb":
            # Avoid treating a passing swing as a planted foot. Look for
            # sustained separation near the measured rise with the high foot ahead.
            if abs(abs(dz)-self.rise) > self.LEVEL or dx*(1 if dz > 0 else -1) < self.LEAD:
                self.split = None
                return
            if (self.split is None or abs(dx-self.split[1]) > .035
                    or abs(dz-self.split[2]) > .015):
                self.split = stamp, dx, dz
            elif stamp-self.split[0] >= self.DWELL_NS:
                self.lead = 0 if dz > 0 else 1
                self.placement = feet[self.lead]
                self.phase = "settle"
                self.note = "앞발 단차 추정 · 속도 0 요청 · 뒷발과 정지 확인 중"
            return

        if abs(dz) > self.LEVEL or abs(dx) > self.ALIGNED:
            self.level_since = None
            if self.phase == "settle" and (1 if self.lead == 0 else -1)*dz < -self.rise*.75:
                self.cancel("반대 발이 다음 단 높이로 상승")
        elif self.level_since is None:
            self.level_since = stamp
        aligned = self.level_since is not None and stamp-self.level_since >= 200_000_000
        if not (stationary and aligned):
            if self.phase == "ready":
                self.cancel("정지 조건 이탈")
            return
        if self.phase != "ready":
            # Relative motion consistent with pelvis moving up and over the
            # lead sole. A sliding or suspended foot violates this assumption.
            if self.phase == "settle":
                x, z = feet[self.lead]
                advanced = self.placement[0]-x >= .05 and self.placement[1]-z >= self.rise*.4
                self.note = "한 단 상승 추정" if advanced else "상승 미확인"
            else:
                self.note = "양발 정렬 추정"
            self.phase = "ready"
            self.note += " · 정지 조건 충족 · 양발 지지 직접 확인 후 새 n → Enter"
