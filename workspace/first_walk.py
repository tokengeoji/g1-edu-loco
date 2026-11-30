# Author: Codex (IIC)
"""Walk forward for two seconds in the open simulator, then stop."""
import time

from simulation.session.client import SimClient


def main():
    sim = SimClient()
    sim.terrain("flat")
    sim.mode("walk")
    sim.key("v")
    sim.key("\r")
    sim.resume()
    try:
        for _ in range(20):
            sim.move(0.20)
            time.sleep(0.10)
    finally:
        sim.stop()
    print(sim.status())


if __name__ == "__main__":
    main()
