# Author: Codex (IIC)
"""Bounded contact continuation for a separately scored PPO training experiment."""
import math
import os


MODE = "bounded-contact-v1"


def training_contact_mode():
    mode = os.environ.get("G1_STAIR_TRAIN_CONTACT", "strict")
    if mode not in ("strict", MODE, ContactResponse.mode):
        raise ValueError(f"Unknown training contact mode {mode!r}")
    return mode


class BoundedContact:
    """Retain the strict witness even when exposing two extra ticks to the training policy."""
    mode = MODE

    def __init__(self):
        self.strict_witness = None
        self.side_ticks = 0

    def observe(self, tick, contacts, body_contact, slip_witness):
        side = [c for c in contacts if not c.is_top and c.normal_n > 0]
        self.side_ticks = self.side_ticks + 1 if side else 0
        lateral = 0.
        benign_candidate = bool(side) and not body_contact
        for c in side:
            if c.normal_w is None or len(c.normal_w) != 3:
                benign_candidate = False
                continue
            nz = c.normal_w[2]
            lateral += c.normal_n * math.sqrt(max(0., 1-nz*nz))
            benign_candidate &= .8 < nz < .95
        # This is a curriculum budget, not a contact classification used for safe completion.
        defer_side = benign_candidate and lateral < 20 and self.side_ticks < 3
        if self.strict_witness is None:
            if side:
                self.strict_witness = dict(tick=tick,cause="foot_side_collision")
            elif slip_witness:
                self.strict_witness = dict(tick=tick,cause="loaded_foot_slip")
        # A confirmed material-slip violation remains latched. At most 4 ms of extra
        # response is visible; a large burst ends this physics step as usual.
        defer_slip = bool(slip_witness and tick-slip_witness["accepted_tick"] < 2
                          and slip_witness["contiguous_path_m"] <= .010)
        return defer_side, defer_slip, lateral


class ContactResponse:
    """One bounded opportunity per sampled episode to respond to a minor strict violation."""
    mode = "bounded-contact-v2"
    window_ticks = 20
    cost_per_s = .5
    max_slip_path_m = .010

    def __init__(self, last_tick):
        self.last_tick = last_tick
        self.strict_witness = None
        self.start = None
        self.deferred_ticks = 0
        self.issued_ticks = []

    def issued(self, tick, *, current_tick):
        if tick != current_tick:
            return  # Continuation of a previously issued target after restoring a mid-hold state.
        # Called when the policy actually issues a new target, after the observation at tick.
        if self.start is not None and self.start <= tick < self.start + self.window_ticks:
            if not self.issued_ticks or self.issued_ticks[-1] != tick:
                self.issued_ticks.append(int(tick))

    def observe_tick(self, tick, contacts, nonfoot_impact, slip_witness, slip):
        from simulation.isaaclab.stair_slip import MAX_WINDOW_EXCESS_M

        sides = [c for c in contacts if not c.is_top and c.normal_n > 0]
        cause = ("body_collision" if nonfoot_impact else "foot_side_collision" if sides else
                 "loaded_foot_slip" if slip_witness else None)
        if cause and self.strict_witness is None:
            self.strict_witness = dict(tick=int(tick), cause=cause)
        if nonfoot_impact:
            return False, "body_collision"
        lateral_n = 0.
        for c in sides:
            if c.normal_w is None or len(c.normal_w) != 3 or not .8 < c.normal_w[2] < .95:
                return False, "foot_side_collision"
            lateral_n += c.normal_n * math.sqrt(1 - c.normal_w[2]**2)
        if not math.isfinite(lateral_n) or lateral_n >= 20.:
            return False, "foot_side_collision"
        # LoadedFootSlip retains the FIRST witness. Check current per-foot state too:
        # either foot can escalate beyond the training budget on a later physics tick.
        if slip_witness and (slip_witness["contiguous_path_m"] > self.max_slip_path_m
                             or max(slip.distance) > self.max_slip_path_m
                             or max(slip.excess) > MAX_WINDOW_EXCESS_M):
            return False, "loaded_foot_slip"
        if self.start is None:
            if cause is None:
                return False, None
            if tick + self.window_ticks > self.last_tick:
                return False, cause
            self.start = int(tick)
        if tick - self.start >= self.window_ticks:
            return False, self.strict_witness["cause"]
        self.deferred_ticks += 1
        return True, None

    def report(self):
        return dict(response_window_ticks=self.window_ticks, response_start_tick=self.start,
                    response_deferred_ticks=self.deferred_ticks, response_policy_action_ticks=self.issued_ticks.copy(),
                    response_cost_per_s=self.cost_per_s)


def install_training_contact(tracker, mode, limit_ticks):
    if mode == MODE:
        tracker.training_contact = BoundedContact()
    elif mode == ContactResponse.mode:
        from simulation.isaaclab.stair_slip import DT
        tracker.training_contact = ContactResponse(min(limit_ticks, round(tracker.course.horizon_s / DT)))
    elif mode != "strict":
        raise ValueError(f"Unknown training contact mode {mode!r}")
