# Author: Codex (IIC)
"""Operate an existing G1 simulator from an interactive terminal or one command."""

import json
import math
import select
import sys
import time

from .client import SimClient, SimError


HELP = """G1 시뮬레이터 콘솔
  terrain flat                  평지
  terrain stairs [단수 높이 깊이]   계단, 기본 4단 × 높이 0.15 m × 깊이 0.35 m
  terrain ramp [각도]            경사로, 기본 12도
  scene                         현재 지형에서 정지 장면 열기
  teleop                        현재 모의 FSM에 키보드 연결 · 모드 키 → Enter로 전환
  fsm                           현재·기본 모의 FSM 확인
  walk                          보행 장면 열기
  move VX [VY [YAW]]            보행 중 1초 속도 입력 (앞·왼쪽 m/s, 좌회전 rad/s)
  policy                        현재 지형에서 계단 정책 준비 (resume으로 시작)
  stop / pause / resume         정지 / 일시정지 / 재개
  status / health               위치·지형·실행 상태 / 관절 상태
  camera capture NAME           현재 머리 RGB·깊이와 최근 계단 정책 입력 저장
  idle stand / idle policy      기립 관절 제어 / 보행 정책에 속도 0 입력
  record start NAME / stop      현재 창의 명령·물리 상태 기록 / 저장
  help / exit                   도움말 / 콘솔 나가기 (시뮬레이터는 계속 실행)
예시   teleop → f 상태 확인 → 8 → Enter → i 전진 → k 정지"""


ISAAC_501_LABEL = "실기체 501 보행 입력 모사"
ISAAC_WALK_HINT = "연구실 기체에서 전진한 절차를 쓰려면 8 → 4초 안에 Enter → f로 모의 FSM 501 확인 → i 전진."


def teleop_help(run_fsm_id=802, *, engine=None):
    from g1_teleop.__main__ import mode_menu
    from g1_teleop.control import MODES, run_mode

    if engine == "Isaac Gym":
        menu = (ISAAC_WALK_HINT + "\n"
                "  8     모의 FSM 501 · Unitree 공개 전신 보행 정책이 허리 3축을 포함한 29축을 제어\n"
                f"  v     일반 보행(500)     2  Run 입력({run_fsm_id}) · 같은 공개 정책 사용\n"
                "  1     기립(4)           4  보행 500/501에서 정지 시 기립 설정")
    else:
        modes = {**MODES, "2": run_mode(run_fsm_id)}
        menu = (mode_menu(modes) + "\n"
                f"시뮬레이터 보행은 v(500), 8(501), 2({run_fsm_id})에서 같은 공개 보행 정책을 사용합니다.")
    return (menu + "\n"
            "  b     모의 기본 기립 (FSM 502) · b → Enter\n"
            "1은 고정 기립입니다. 댐핑(0), 쪼그림(3/6), 의자 앉기(7/9), 연속 제자리걸음(5), "
            "Run 속도 단계(!/@/#/$)는 모델에서 지원하지 않습니다.\n"
            "이동 i/, 전후 · j/l 회전 · Shift+J/L 옆걸음 · 방향키 지원 · k/Space 정지\n"
            "u/o/m/. 회전 이동 · U/O/M/> 대각선 · q/z 전체, w/x 직선, e/c 회전 배율\n"
            "f 현재 FSM · ? 전체 키 · 마지막 이동 키 입력 후 1초에 정지 · Ctrl+C 또는 Ctrl+D로 조작 종료")


def fsm_text(status):
    current = status.get("fsm_id")
    if current is None:
        return "모의 FSM 정보 미제공"
    label = status.get("fsm_label")
    text = f"현재 모의 FSM={current}"
    if label:
        text += f" ({label})"
    if status.get("default_fsm_id") is not None:
        text += f" · 기본 FSM={status['default_fsm_id']}"
    if "waist_dof_count" in status:
        text += f" · 전체 {status['joint_count']}축 · 허리 가동 {status['waist_dof_count']}축"
    return text


def status_text(status):
    if not isinstance(status, dict) or "mode" not in status:
        return json.dumps(status, ensure_ascii=False)
    course = status.get("course", {})
    terrain = status["terrain"]
    if terrain == "stairs" and "step_count" in course:
        terrain = f"계단 {course['step_count']}단 · 높이 {course['riser_height_m']:g} m · 깊이 {course['going_m']:g} m"
    elif terrain == "ramp" and "angle_deg" in course:
        terrain = f"경사로 {course['angle_deg']:g}°"
    elif terrain == "flat":
        terrain = "평지"
    state = "일시정지" if status["paused"] else "실행 중"
    mode = f"{status['engine']} · {status['mode']}" if status.get("engine") else status["mode"]
    lines = [f"{mode} · {state} · {terrain} · t={status['sim_time_s']:.3f} s"]
    if "fsm_id" in status:
        lines.append(fsm_text(status))
    if "viewer_open" in status:
        lines.append("화면 열림" if status["viewer_open"] else "백그라운드 실행 · g1 viewer로 창 열기")
    if status.get("viewer_reopened_with_pose_reset"):
        lines.append("창 닫기 후 다시 열어 현재 지형의 502 시작 자세로 돌아갔습니다.")
    if status.get("controller_backend"):
        lines.append(f"실행 제어기 {status['controller_backend']} · 무입력 설정 {status.get('idle_controller')}")
    if status.get("waist_position_rad"):
        yaw, roll, pitch = status["waist_position_rad"]
        lines.append(f"허리 실측(rad) yaw={yaw:+.3f} roll={roll:+.3f} pitch={pitch:+.3f}")
    if "base_position_m" in status:
        x, y, z = status["base_position_m"]
        lines.append(f"몸체 위치 x={x:.3f} y={y:.3f} z={z:.3f} m")
    if "command" in status:
        vx, vy, yaw = status["command"]
        lines.append(f"목표 vx={vx:.2f} vy={vy:.2f} m/s · yaw={yaw:.2f} rad/s")
    if status.get("outcome"):
        lines.append(f"보행 결과 {status['outcome']}")
    return "\n".join(lines)


def teleop(client):
    from g1_teleop.__main__ import TerminalKeys, keyboard_terminal

    if not sys.stdin.isatty():
        raise ValueError("teleop은 키를 입력할 수 있는 터미널에서 실행하세요.")
    status = client.status()
    fd = sys.stdin.fileno()
    keys = TerminalKeys()
    keys.commands += b"b"  # Only this terminal accepts the simulator's standby key.
    moving_key = deadline = None

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    try:
        with keyboard_terminal(fd, interrupted):
            print(teleop_help(status["run_fsm_id"], engine=status.get("engine")) + "\n" + fsm_text(status), flush=True)
            while True:
                if deadline is not None and time.monotonic() >= deadline:
                    moving_key = deadline = None
                if not select.select([fd], [], [], 0.2)[0]:
                    continue
                key = keys.read_from(fd, moving_key, deadline)
                if key == keys.exit_key:
                    break
                reply = client.key(key)
                moving_key, deadline = reply["moving_key"], reply["deadline"]
                if reply.get("message"):
                    print(reply["message"], flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        client.key("k")
    return "키보드 조작 종료 · 목표 속도 0"


def number(value):
    try:
        result = float(value)
    except ValueError as exc:
        raise ValueError(f"숫자를 입력하세요 ({value}).") from exc
    if not math.isfinite(result):
        raise ValueError("유한한 숫자를 입력하세요.")
    return result


def execute(client, words):
    """Execute the same command words in one-shot and interactive modes."""
    command, *args = words
    if command == "viewer":
        if args not in ([], ["show"], ["hide"]):
            raise ValueError("사용법  g1 viewer | g1 viewer hide")
        result = client.request("viewer", visible=args != ["hide"])
    elif command == "camera":
        if len(args) != 2 or args[0] != "capture":
            raise ValueError("사용법  camera capture 이름")
        return json.dumps(client.capture_camera(args[1]), ensure_ascii=False, indent=2)
    elif command == "record":
        if len(args) == 2 and args[0] == "start":
            info = client.start_recording(args[1])
        elif args == ["stop"]:
            info = client.stop_recording()
        elif args in ([], ["status"]):
            info = client.request("record", action="status")
        else:
            raise ValueError("사용법  record start 이름 | record stop | record status")
        return json.dumps(info, ensure_ascii=False, indent=2)
    elif command == "idle" and args in (["stand"], ["policy"]):
        result = client.idle(args[0])
    elif command == "terrain":
        if len(args) == 1:
            result = client.terrain(args[0])
        elif len(args) == 4 and args[0] == "stairs":
            try:
                steps = int(args[1])
            except ValueError as exc:
                raise ValueError("계단 단수는 정수로 입력하세요.") from exc
            result = client.terrain("stairs", steps=steps, step_height=number(args[2]), step_depth=number(args[3]))
        elif len(args) == 2 and args[0] == "ramp":
            result = client.terrain("ramp", slope_deg=number(args[1]))
        else:
            raise ValueError("사용법  terrain flat | terrain stairs [단수 높이 깊이] | terrain ramp [각도]")
    elif command == "waist":
        if not args:
            result = client.status()
        elif len(args) == 3:
            result = client.waist(*map(number, args))
        else:
            raise ValueError("사용법  g1 waist [YAW ROLL PITCH] (rad, 502 기립)")
    elif command == "move":
        if not 1 <= len(args) <= 3:
            raise ValueError("사용법  move VX [VY [YAW]]")
        result = client.move(*map(number, args))
    elif args:
        raise ValueError(f"{command} 명령은 인자를 받지 않습니다. help로 사용법을 확인하세요.")
    elif command in ("help", "--help", "-h", "?"):
        return HELP
    elif command == "teleop":
        return teleop(client)
    elif command in ("walk", "policy", "scene"):
        result = client.mode(command)
    elif command == "health":
        from simulation.monitoring.health import format_health
        sample = client.health()
        return format_health(sample, sample["source"])
    elif command == "fsm":
        return fsm_text(client.status())
    elif command in ("status", "pause", "resume", "stop"):
        result = client.request(command)
    elif command == "exit":
        return None
    else:
        raise ValueError(f"알 수 없는 명령 '{command}'. help로 사용법을 확인하세요.")
    return status_text(result)


def main(argv=None):
    words = sys.argv[1:] if argv is None else argv
    client = SimClient()
    if words:
        try:
            answer = execute(client, words)
        except (SimError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1
        if answer is not None:
            print(answer)
        return 0

    try:
        print(status_text(client.status()))
    except SimError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(HELP)
    while True:
        try:
            words = input("g1> ").split()
            if not words:
                continue
            answer = execute(client, words)
            if answer is None:
                return 0
            print(answer)
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        except (SimError, ValueError) as exc:
            print(exc, file=sys.stderr, flush=True)


if __name__ == "__main__":
    sys.exit(main())
