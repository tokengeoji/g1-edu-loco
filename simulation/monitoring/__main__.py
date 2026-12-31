# Author: Codex (IIC)
"""Observe a local walking simulation without opening a DDS participant."""

import argparse
from ipaddress import IPv4Address
import socket
import sys
from pathlib import Path

from g1stairs.monitoring.dashboard import Recording, serve

from .health import Latest, terminal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="walk run directory containing state/")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tty", action="store_true", help="watch joint activity in the terminal")
    mode.add_argument("--replay", action="store_true", help="browse saved samples in the dashboard")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        if args.replay:
            source = Recording(args.run_dir / "state")
            if source.metadata["source"] != "mujoco" or not source.metadata["complete"]:
                raise ValueError("Replay requires a completed MuJoCo recording")
        else:
            source = Latest(args.run_dir)
        if args.tty:
            terminal(source)
        else:
            serve(source, str(IPv4Address(socket.INADDR_LOOPBACK)), args.port)
    except KeyboardInterrupt:
        return 0
    except (OSError, KeyError, ValueError) as err:
        print(f"simulation monitor: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
