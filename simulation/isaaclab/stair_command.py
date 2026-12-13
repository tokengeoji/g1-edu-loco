# Author: Codex (IIC)
"""Select and replay the externally supplied straight-line operator command."""
import os


OPERATOR_ONLY_EVAL = "ordinal-waypoint-operator-eval"
OBSERVED_SWING_EVAL = "observed-swing-foot-eval"
PLANTED_RESTART_EVAL = "planted-toe-restart-eval"
ASCENT_SWEEP_EVAL = "ascent-foot-sweep-eval"
OPERATOR_CLOCK_PROTOCOL = "operator-clock-v1"
ARRIVAL_PROTOCOL = "arrival-latched-v1"
# Half-open 500 Hz intervals. The script is identical for every robot and scene.
FORWARD_INTERVALS = ((500, 2950), (3950, 6150))


def command_protocol():
    value = os.environ.get("G1_STAIR_COMMAND_PROTOCOL", ARRIVAL_PROTOCOL)
    if value not in (OPERATOR_CLOCK_PROTOCOL, ARRIVAL_PROTOCOL):
        raise ValueError(f"Unknown G1_STAIR_COMMAND_PROTOCOL {value!r}")
    return value


def operator_clock_command(accepted_tick):
    if accepted_tick < 0 or int(accepted_tick) != accepted_tick:
        raise ValueError("The operator requires a nonnegative integer 500 Hz clock")
    forward = any(start <= accepted_tick < stop for start, stop in FORWARD_INTERVALS)
    return [.5 if forward else 0., 0., 0.]


def verify_archived_commands(path, archive, expected_protocol):
    """Validate the independent trial's entire active decision stream against the operator."""
    import numpy as np
    for lane in archive["lanes"]:
        recorded = lane["course_geometry"].get("command_protocol", ARRIVAL_PROTOCOL)
        if recorded != expected_protocol:
            raise ValueError("Recorded course used a different source of operator commands")
    if expected_protocol == ARRIVAL_PROTOCOL:
        return
    if expected_protocol != OPERATOR_CLOCK_PROTOCOL or archive.get("physics_dt_s") != .002:
        raise ValueError("Independent evaluation used a different command protocol or physics clock")
    with np.load(path, allow_pickle=False) as data:
        ticks, slots, commands = data["action_episode_tick"], data["action_slot"], data["action_command"]
    if len(ticks) != len(slots) or commands.shape != (len(ticks), 3):
        raise ValueError("Incomplete active decision stream")
    for i, lane in enumerate(archive["lanes"]):
        lane_ticks = ticks[slots == i]
        if (lane["slot"] != i or len(lane_ticks) != lane["policy_steps"] or
                not np.array_equal(lane_ticks, np.arange(len(lane_ticks)) * 10)):
            raise ValueError("Independent evaluation lost or reordered active policy commands")
    if len(ticks) != sum(lane["policy_steps"] for lane in archive["lanes"]):
        raise ValueError("Unexpected decision slots in operator stream")
    expected = np.asarray([operator_clock_command(tick) for tick in ticks]).reshape(-1, 3)
    if not np.array_equal(commands, expected):
        raise ValueError("Published action stream includes an unexpected command cue")
