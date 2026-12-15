# Author: Codex (IIC)
"""Physics-tick evidence for loaded foot slip; external contact points on stationary terrain."""
from collections import deque
import math
import os


from simulation.isaaclab.stair_contact_motion import LEGACY, MATERIAL, RULE_IDS, configured_estimator


LEGACY_SAFE_GAIT_RULE_ID = "impact-free-balanced-route-slip-v3"
MATERIAL_GAIT_RULE_ID = "impact-free-balanced-route-slip-material-v4"
MATERIAL_PHASE = os.environ.get("G1_STAIR_MATERIAL_PHASE", "0")
if MATERIAL_PHASE not in ("0", "1") or (MATERIAL_PHASE == "1" and configured_estimator() != MATERIAL):
    raise ValueError("The material safety phase requires material-displacement-v2")
SAFE_GAIT_RULE_ID = MATERIAL_GAIT_RULE_ID if MATERIAL_PHASE == "1" else LEGACY_SAFE_GAIT_RULE_ID
SLIP_RULE_ID = RULE_IDS[MATERIAL if MATERIAL_PHASE == "1" else LEGACY]
DT = .002
WINDOW_TICKS = 500
SPEED_FLOOR_M_S = .06
MAX_BURST_TICKS = 10
MAX_BURST_M = .009
MAX_WINDOW_EXCESS_M = .013


def slip_criteria(method=None):
    return dict(rule_id=RULE_IDS[method or configured_estimator()], dt_s=DT, min_bodyweight_fraction=.1, speed_floor_m_s=SPEED_FLOOR_M_S,
                max_contiguous_above_floor_s=MAX_BURST_TICKS * DT, max_contiguous_above_floor_path_m=MAX_BURST_M,
                window_s=WINDOW_TICKS * DT, max_window_excess_distance_m=MAX_WINDOW_EXCESS_M)


class LoadedFootSlip:
    """Measure both feet independently across all surfaces on every accepted tick."""
    def __init__(self, method=None):
        self.rule_id = RULE_IDS[method or configured_estimator()]
        self.ticks = 0
        self.bursts = [0, 0]
        self.distance = [0., 0.]
        self.window = [deque(), deque()]
        self.excess = [0., 0.]
        self.max_burst_ticks = [0, 0]
        self.max_burst_m = [0., 0.]
        self.max_window_m = [0., 0.]
        self.total_loaded_m = [0., 0.]
        self.loaded_ticks = [0, 0]
        self.witness = None

    def observe(self, tick, load_n, speed_force_n_m_s, threshold_n):
        if tick != self.ticks + 1 or len(load_n) != 2 or len(speed_force_n_m_s) != 2:
            raise ValueError("Slip measurement requires two feet and contiguous accepted ticks starting at 1")
        if not math.isfinite(threshold_n) or threshold_n <= 0:
            raise ValueError("Slip measurement requires a positive finite load threshold")
        self.ticks = int(tick)
        for foot in range(2):
            load, weighted = float(load_n[foot]), float(speed_force_n_m_s[foot])
            if not (math.isfinite(load) and math.isfinite(weighted) and load >= 0 and weighted >= 0):
                raise ValueError("Invalid loaded-foot measurement")
            if not load and weighted:
                raise ValueError("Tangential contact velocity integral without normal force")
            speed = weighted / load if load >= threshold_n else 0.
            if load >= threshold_n:
                self.loaded_ticks[foot] += 1
                self.total_loaded_m[foot] += speed * DT
            window = self.window[foot]
            while window and window[0][0] <= tick - WINDOW_TICKS:
                self.excess[foot] -= window.popleft()[1]
            if not window:
                self.excess[foot] = 0.
            if speed > SPEED_FLOOR_M_S:
                self.bursts[foot] += 1
                self.distance[foot] += speed * DT
                extra = (speed - SPEED_FLOOR_M_S) * DT
                self.excess[foot] += extra
                window.append((tick, extra))
            else:
                self.bursts[foot] = 0
                self.distance[foot] = 0.
            self.max_burst_ticks[foot] = max(self.max_burst_ticks[foot], self.bursts[foot])
            self.max_burst_m[foot] = max(self.max_burst_m[foot], self.distance[foot])
            self.max_window_m[foot] = max(self.max_window_m[foot], self.excess[foot])
            if self.witness is None:
                exceeded = []
                if self.bursts[foot] > MAX_BURST_TICKS:
                    exceeded.append("contiguous_duration")
                if self.distance[foot] > MAX_BURST_M + 1e-12:
                    exceeded.append("contiguous_path")
                if self.excess[foot] > MAX_WINDOW_EXCESS_M + 1e-12:
                    exceeded.append("rolling_excess_path")
                if exceeded:
                    self.witness = dict(cause="loaded_foot_slip", accepted_tick=int(tick), time_s=tick * DT,
                                        foot=("left", "right")[foot], speed_m_s=speed, top_load_n=load,
                                        contiguous_ticks=self.bursts[foot], contiguous_path_m=self.distance[foot],
                                        rolling_excess_path_m=self.excess[foot], exceeded=exceeded)
        return self.witness

    def report(self):
        return dict(slip_rule_id=self.rule_id, slip_checked_ticks=self.ticks, slip_violation=self.witness,
                    slip_max_contiguous_s=[v * DT for v in self.max_burst_ticks],
                    slip_max_contiguous_path_m=self.max_burst_m.copy(), slip_max_window_excess_m=self.max_window_m.copy(),
                    slip_total_loaded_path_m=self.total_loaded_m.copy(), slip_loaded_ticks=self.loaded_ticks.copy())


def slip_report_valid(report, ticks):
    """Require physical support evidence for both feet, finite bounds and a matching rule."""
    if (report.get("slip_rule_id") not in RULE_IDS.values() or type(ticks) is not int or ticks < 1
            or type(report.get("slip_checked_ticks")) is not int or report["slip_checked_ticks"] != ticks
            or "slip_violation" not in report or report["slip_violation"] is not None):
        return False
    if report.get("gait_rule_id") == MATERIAL_GAIT_RULE_ID and report["slip_rule_id"] != RULE_IDS[MATERIAL]:
        return False
    loaded = report.get("slip_loaded_ticks")
    if (not isinstance(loaded, list) or len(loaded) != 2
            or not all(type(x) is int and 0 < x <= ticks for x in loaded)):
        return False
    for field, limit in (("slip_max_contiguous_s", MAX_BURST_TICKS * DT),
                         ("slip_max_contiguous_path_m", MAX_BURST_M),
                         ("slip_max_window_excess_m", MAX_WINDOW_EXCESS_M)):
        values = report.get(field)
        if not isinstance(values, list) or len(values) != 2 or not all(
                type(x) in (float, int) and math.isfinite(x) and 0 <= x <= limit + 1e-12 for x in values):
            return False
    return True
