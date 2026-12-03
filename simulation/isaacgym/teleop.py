# Author: Codex (IIC)
"""Connect the robot's keyboard controller to the isolated Isaac Gym sport service."""

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

from g1_teleop.__main__ import add_keyboard_options, connect, interact, live_session_lock, show
from g1_teleop.control import Controller, EndSession, LAB_RUN_FSM, MAX_STRAIGHT_SPEED, RUN_IDS
from simulation.session.client import SimClient
from simulation.session.fsm import STANDBY, STANDBY_LABEL
from simulation.session.shell import ISAAC_501_LABEL, teleop_help


def check_simulator_network():
    # Verify the Compose topology before initializing the native DDS channel.
    devices = Path("/sys/class/net")
    if {dev.name for dev in devices.iterdir()} != {"lo", "eth0"}:
        raise RuntimeError("Isaac Gym 전용 Docker 네트워크에서 실행하세요.")
    nic = devices / "eth0"
    if (nic / "ifindex").read_text() == (nic / "iflink").read_text():
        raise RuntimeError("eth0가 Docker 가상 이더넷 인터페이스여야 합니다.")
    for entry in Path("/proc/self/net/route").read_text().splitlines()[1:]:
        _, destination, _, flags, _, _, _, mask, *_ = entry.split()
        if destination == mask == "00000000" and int(flags, 16) & 1:
            raise RuntimeError("Isaac Gym 전용 Docker 네트워크에 외부 기본 경로가 설정되어 있습니다.")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="g1 teleop", description="Isaac Gym G1 · Unitree SDK2 키보드 제어")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="실행 중인 시뮬레이터를 실시간 조종 (기본값)")
    mode.add_argument("--status", action="store_true", help="Isaac Gym sport 서비스에서 현재 FSM과 API 버전 조회")
    parser.add_argument("--interface", choices=("eth0",), default="eth0", help="전용 Docker DDS 인터페이스")
    parser.add_argument("--domain", type=int, choices=(0,), default=0, help="전용 Docker DDS 도메인")
    parser.add_argument("--service", choices=("auto", "sport"), default="auto")
    add_keyboard_options(parser)
    args = parser.parse_args(argv)
    if args.straight_speed is not None and not 0 < args.straight_speed <= MAX_STRAIGHT_SPEED:
        parser.error(f"--straight-speed는 0보다 크고 {MAX_STRAIGHT_SPEED:.2f} m/s 이하여야 합니다.")
    if args.status and (args.timed_velocity or args.straight_speed is not None):
        parser.error("--timed-velocity와 --straight-speed는 키보드 조종 시에만 적용됩니다.")
    if not args.status and not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("키보드 제어에는 대화형 TTY가 필요합니다. docker exec -it로 실행하세요.")
    try:
        check_simulator_network()
        if SimClient(timeout=3).status().get("engine") != "Isaac Gym":
            raise RuntimeError("이 컨테이너의 Isaac Gym 물리 세션을 확인할 수 없습니다.")
        with nullcontext() if args.status else live_session_lock("Isaac Gym"):
            client, service, fsm = connect(args.domain, args.interface, args.service)
            show(f"현재 FSM={fsm} · NIC={args.interface} · DDS domain={args.domain} · service={service}",
                 "[Isaac Gym] ")
            if args.status:
                show(f"보행 서비스 API 버전={client.GetServerApiVersion()}", "[Isaac Gym] ")
                return 0
            run_fsm = args.run_fsm or (fsm if fsm in RUN_IDS else LAB_RUN_FSM)
            controller = Controller(client, run_fsm=run_fsm, straight_speed=args.straight_speed,
                                    timed_velocity=args.timed_velocity)
            controller.modes = {key: controller.modes[key] for key in ("1", "2", "4", "v")}
            controller.modes["8"] = ("fsm", 501, ISAAC_501_LABEL)
            controller.modes["b"] = ("fsm", STANDBY, STANDBY_LABEL)
            interact(controller, live=True, target="Isaac Gym", key_guide=teleop_help(run_fsm, engine="Isaac Gym"))
    except EndSession:
        return 0
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, RuntimeError) as error:
        print(f"Isaac Gym 텔레옵 연결 오류: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
