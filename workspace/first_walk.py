# Author: Codex (IIC)
"""Apply a forward command for two seconds in the open simulator, then stop."""
import argparse
import time

from simulation.session.client import SimClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsm", type=int, choices=(501, 500, 802), default=501,
                        help="501 walks, 802 holds position, and 500 leaves the current FSM unchanged")
    args = parser.parse_args()
    sim = SimClient()
    sim.terrain("flat")
    sim.mode("walk")
    sim.key({501: "8", 500: "v", 802: "2"}[args.fsm])
    sim.key("\r")
    observed = sim.fsm()
    if observed != args.fsm:
        parser.exit(1, f"요청 FSM={args.fsm}, 현재 FSM={observed}. 전진 시험을 시작하지 않았습니다.\n")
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
