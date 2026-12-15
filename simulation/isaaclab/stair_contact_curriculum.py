# Author: Codex (IIC)
"""Bounded contact continuation for a separately scored PPO training experiment."""
import math
import os


MODE = "bounded-contact-v1"


def training_contact_mode():
    mode = os.environ.get("G1_STAIR_TRAIN_CONTACT", "strict")
    if mode not in ("strict", MODE, ContactResponse.mode, FirstAscentLipResponse.mode, FirstAscentLipAction.mode):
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

    def eligible_side(self, contact):
        normal = contact.normal_w
        return normal is not None and len(normal) == 3 and .8 < normal[2] < .95

    def over_side_budget(self, lateral_n):
        return not math.isfinite(lateral_n) or lateral_n >= 20.

    def hard_slip(self, witness, slip):
        from simulation.isaaclab.stair_slip import MAX_WINDOW_EXCESS_M

        return (witness["contiguous_path_m"] > self.max_slip_path_m
                or max(slip.distance) > self.max_slip_path_m
                or max(slip.excess) > MAX_WINDOW_EXCESS_M)

    def observe_tick(self, tick, contacts, nonfoot_impact, slip_witness, slip):

        sides = [c for c in contacts if not c.is_top and c.normal_n > 0]
        cause = ("body_collision" if nonfoot_impact else "foot_side_collision" if sides else
                 "loaded_foot_slip" if slip_witness else None)
        if cause and self.strict_witness is None:
            self.strict_witness = dict(tick=int(tick), cause=cause)
        if nonfoot_impact:
            return False, "body_collision"
        lateral_n = 0.
        eligible = True
        for c in sides:
            normal = c.normal_w
            if normal is None or len(normal) != 3 or not -1. <= normal[2] <= 1.:
                return False, "foot_side_collision"
            eligible &= self.eligible_side(c)
            lateral_n += c.normal_n * math.sqrt(1 - normal[2]**2)
        if self.over_side_budget(lateral_n) or not eligible:
            return False, "foot_side_collision"
        # LoadedFootSlip retains the FIRST witness. Check current per-foot state too:
        # either foot can escalate beyond the training budget on a later physics tick.
        if slip_witness and self.hard_slip(slip_witness, slip):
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


class FirstAscentLipResponse(ContactResponse):
    """Offer two policy periods only for a light brush of the first ascending front lip."""

    mode = "first-ascent-lip-v1"
    contact_band_m = .010
    # 20 N sustained for one 20 ms command interval. Sum contact magnitudes across
    # feet and all intervening accepted physics ticks in this single episode.
    impulse_budget_ns = 20. * .020

    def __init__(self, last_tick, tracker):
        super().__init__(last_tick)
        self.order = tracker.up
        self.name = tracker.course.up_treads[0] if self.order is not None else None
        self.side_impulse_ns = 0.
        self.front = tracker.course.truth["start_x_m"]
        self.top = tracker.course.spawn_floor_z + tracker.course.rise_m

    def eligible_side(self, contact):
        if self.order is None or self.order.levels > 1 or contact.surface != self.name:
            return False
        normal = contact.normal_w
        point = contact.point_w
        return (normal is not None and point is not None and len(normal) == len(point) == 3
                and .80 <= normal[2] < .95 and normal[0] < -abs(normal[1])
                and abs(point[0] - self.front) <= self.contact_band_m
                and abs(point[2] - self.top) <= self.contact_band_m)

    def over_side_budget(self, lateral_n):
        from simulation.isaaclab.stair_slip import DT

        self.side_impulse_ns += lateral_n * DT
        return not math.isfinite(self.side_impulse_ns) or self.side_impulse_ns >= self.impulse_budget_ns

    def hard_slip(self, witness, slip):
        return True

    def report(self):
        return dict(**super().report(), side_impulse_ns=self.side_impulse_ns,
                    side_impulse_budget_ns=self.impulse_budget_ns)


class FirstAscentLipAction(FirstAscentLipResponse):
    """Latch cumulative escalation but allow one newly issued 20 ms target to take effect."""

    mode = "first-ascent-lip-v2"
    charge_term = "first_lip_response_cost"
    max_impulse_cost = .05

    def __init__(self, last_tick, tracker):
        super().__init__(last_tick, tracker)
        self.current_tick = 0
        self.at_lip = False
        self.escalated_tick = None
        self.immediate_impulse_tick = None
        self.impulse_cost = 0.
        self.early_end_cost = 0.
        self.account_closed = False

    def observe_tick(self, tick, contacts, nonfoot_impact, slip_witness, slip):
        self.current_tick = tick
        if not self.at_lip and not nonfoot_impact and not slip_witness:
            sides = [c for c in contacts if not c.is_top and c.normal_n > 0.]
            self.at_lip = bool(sides) and all(self.eligible_side(c) for c in sides)
        return super().observe_tick(tick, contacts, nonfoot_impact, slip_witness, slip)

    def over_side_budget(self, lateral_n):
        from simulation.isaaclab.stair_policy import POLICY_TICKS
        from simulation.isaaclab.stair_slip import DT

        if not self.at_lip:
            return False
        impulse = lateral_n * DT
        self.side_impulse_ns += impulse
        if not math.isfinite(impulse) or impulse >= self.impulse_budget_ns:
            self.immediate_impulse_tick = self.current_tick
            return True
        if self.escalated_tick is None and self.side_impulse_ns >= self.impulse_budget_ns:
            self.escalated_tick = self.current_tick
        return (self.escalated_tick is not None and bool(self.issued_ticks)
                and self.current_tick >= self.issued_ticks[0] + POLICY_TICKS)

    def apply_cost(self, reward, *, terminal):
        from simulation.isaaclab.stair_slip import DT

        if not self.at_lip or self.account_closed:
            return
        goal = self.max_impulse_cost * min(self.side_impulse_ns / self.impulse_budget_ns, 1.)
        if terminal and self.deferred_ticks < self.window_ticks:
            # An immediate strike or a subsequent hard termination cannot avoid
            # the remainder of the ordinary 40 ms cost or the capped impulse cost.
            self.early_end_cost = (self.window_ticks - self.deferred_ticks) * DT * self.cost_per_s
            goal = self.max_impulse_cost
        reward[self.charge_term] = -(goal - self.impulse_cost + self.early_end_cost)
        self.impulse_cost = goal
        self.account_closed = terminal

    def report(self):
        return dict(**super().report(), cumulative_escalation_tick=self.escalated_tick,
                    instantaneous_escalation_tick=self.immediate_impulse_tick,
                    response_impulse_cost=self.impulse_cost, response_early_end_cost=self.early_end_cost)


def apply_training_response_cost(tracker, reward, reason):
    guard = tracker.training_contact
    if isinstance(guard, FirstAscentLipAction):
        guard.apply_cost(reward, terminal=reason is not None)


def install_training_contact(tracker, mode, limit_ticks):
    if mode == MODE:
        tracker.training_contact = BoundedContact()
    elif mode in (ContactResponse.mode, FirstAscentLipResponse.mode, FirstAscentLipAction.mode):
        from simulation.isaaclab.stair_slip import DT
        end = min(limit_ticks, round(tracker.course.horizon_s / DT))
        if mode == ContactResponse.mode:
            tracker.training_contact = ContactResponse(end)
        else:
            guard = FirstAscentLipAction if mode == FirstAscentLipAction.mode else FirstAscentLipResponse
            tracker.training_contact = guard(end, tracker)
    elif mode != "strict":
        raise ValueError(f"Unknown training contact mode {mode!r}")
