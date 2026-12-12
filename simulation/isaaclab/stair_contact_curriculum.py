# Author: Codex (IIC)
"""Bounded contact continuation for a separately scored PPO training experiment."""
import math
import os


MODE = "bounded-contact-v1"


def training_contact_mode():
    mode = os.environ.get("G1_STAIR_TRAIN_CONTACT", "strict")
    if mode not in ("strict", MODE):
        raise ValueError(f"Unknown training contact mode {mode!r}")
    return mode


class BoundedContact:
    """Retain the strict witness even when exposing two extra ticks to the training policy."""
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
