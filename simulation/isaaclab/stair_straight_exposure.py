"""Reproducible training exposure to an external forward/stand command, independent of terrain."""
import os

import numpy as np

MODE = "balanced-half-v1"


def exposure_profile():
    value = os.environ.get("G1_STAIR_STRAIGHT_EXPOSURE", "off")
    if value not in ("off", MODE):
        raise ValueError(f"Unknown straight training exposure {value}")
    return value


def direct_lanes(seed, rollout, count):
    # Each physical lane receives both command regimes across two consecutive draws.
    rng = np.random.default_rng(np.random.SeedSequence([seed, rollout // 2, 5201]))
    return rng.permutation(count) % 2 == rollout % 2


def balance_entry_pose(draws, seed, rollout):
    """Keep the original per-lane unsigned draws; balance all quadrants within each regime."""
    mask = direct_lanes(seed, rollout, len(draws))
    rng = np.random.default_rng(np.random.SeedSequence([seed, rollout, 5202]))
    quadrants = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    for direct in (False, True):
        lanes = rng.permutation(np.flatnonzero(mask == direct))
        first = int(rng.integers(4))
        second_pair = [q for q in range(4) if q not in (first, 3-first)]
        third = int(rng.choice(second_pair))
        # Alternating opposite quadrants ensures each marginal is balanced to one
        # even when the size of a treatment group is not divisible by four.
        order = [first, 3-first, third, 3-third]
        for lane, (y_sign, yaw_sign) in zip(lanes, quadrants[np.resize(order, len(lanes))], strict=True):
            row = draws[lane]
            row["y_m"] = float(y_sign * abs(row["y_m"]))
            row["yaw_rad"] = float(yaw_sign * abs(row["yaw_rad"]))


class StraightOperator:
    """Plan common external holds from integrated speed requests only, never true pose or course data."""

    distance_m = (2.20, 4.50)
    dwell_ticks = 1250

    def __init__(self, schedule, seed, rollout):
        self.direct = direct_lanes(seed, rollout, schedule.count)
        self.stops = np.full((schedule.count, 2), 15000, dtype=int)
        distance = np.zeros(schedule.count)
        for tick in range(0, 15000, 10):
            for stage, target in enumerate(self.distance_m):
                reached = (self.stops[:, stage] == 15000) & (distance >= target)
                self.stops[reached, stage] = tick
            distance += np.where(self.hold(tick), 0., schedule.requested(tick)[:, 0]) * .02

    def hold(self, tick):
        first, last = self.stops.T
        return ((first <= tick) & (tick < first + self.dwell_ticks)) | (last <= tick)

    def receipt(self):
        return dict(profile=MODE, gate_free_lanes=self.direct.tolist(), stop_request_distance_m=list(self.distance_m),
                    stop_ticks=self.stops.tolist(), first_dwell_ticks=self.dwell_ticks)
