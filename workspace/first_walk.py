# Author: Codex (IIC)
"""Walk forward for two seconds in the open simulator, then stop."""
import argparse
import time

from simulation.session.client import SimClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsm", type=int, choices=(501, 500, 802), default=501)
    args = parser.parse_args()
    sim = SimClient()
    sim.terrain("flat")
    sim.mode("walk")
    sim.key({501: "8", 500: "v", 802: "2"}[args.fsm])
    sim.key("\r")
    if sim.fsm() != args.fsm:
        raise RuntimeError("보행 모드 전환을 확인하지 못했습니다.")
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
