# Author: Codex (IIC)
"""Run in a disposable, headless Isaac Gym container: python -m simulation.isaacgym.loco_sdk.smoke"""
import time

from g1_teleop.__main__ import connect, live_session_lock
from simulation.isaacgym.teleop import check_simulator_network
from simulation.session.client import SimClient


def wait_for_velocity(world, forward, deadline):
    while time.monotonic() < deadline:
        state = world.status()
        if state["command"] == state["applied_command"] == [forward, 0, 0]:
            return
        time.sleep(.01)
    raise AssertionError(f"Expected vx={forward} in the physics step; last status: {world.status()}")


def main():
    check_simulator_network()
    world = SimClient(timeout=2)
    with live_session_lock("Isaac Gym"):
        state = world.status()
        assert state["engine"] == "Isaac Gym" and state["terrain"] == "flat" and not state["paused"]
        assert state["fsm_id"] == 502 and state["command"] == [0, 0, 0]
        client, service, initial = connect(0, "eth0", "sport")
        assert (service, initial) == ("sport", 502)
        assert client.GetServerApiVersion() == "1.0.0.0"
        try:
            assert client.StopMove() == 0
            assert client.Move(.125, 0, 0) == 3204  # Standby rejects walking.
            assert client.SetFsmId(501) == 0
            assert client.GetFsmId() == (0, 501) and world.fsm() == 501
            assert client.SetFsmId(999) == 3204 and world.fsm() == 501
            assert client.SetSpeedMode(1) == 3203  # Firmware-only API.
            assert client.SetBalanceMode(0) == 0
            assert client.SetVelocity(.125, 0, 0, 864000) == 3204
            assert client.Move(.125, 0, 0) == 0
            wait_for_velocity(world, .125, time.monotonic() + .7)
            assert client.StopMove() == 0
            wait_for_velocity(world, 0, time.monotonic() + .5)
            start = time.monotonic()
            assert client.SetVelocity(.125, 0, 0, .3) == 0
            wait_for_velocity(world, .125, start + .3)
            wait_for_velocity(world, 0, start + .85)  # Shorter than the default one-second Move pulse.
        finally:
            stopped = client.StopMove()
            standby = client.SetFsmId(502)
            assert (stopped, standby) == (0, 0)
        assert client.StopMove() == 0 and client.GetFsmId() == (0, 502)
        assert world.fsm() == 502
    print("SDK2 sport → Isaac Gym: FSM, velocity, expiry and stop verified. Final FSM 502.")


if __name__ == "__main__":
    main()
