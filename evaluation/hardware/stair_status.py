# Author: Codex (IIC)
"""Read the G1 locomotion state for a standalone recording. No motion requests."""
from contextlib import redirect_stdout
import json
import sys


def snapshot(client):
    def read(getter):
        code, value = getter()
        if type(code) is not int or code != 0 or type(value) is not int:
            raise RuntimeError("FSM 조회 응답 오류")
        return value

    gait = read(client.GetFsmId)
    mode = read(client.GetFsmMode)
    if read(client.GetFsmId) != gait:
        raise RuntimeError("조회 중 FSM 변경")
    return gait, mode


if __name__ == "__main__":
    from g1_teleop.__main__ import connect

    try:
        with redirect_stdout(sys.stderr):
            client, _, _ = connect(int(sys.argv[2]), sys.argv[1], "sport")
            state = snapshot(client)
        print(json.dumps(state))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        sys.exit(f"FSM 조회 실패 · {error}")
