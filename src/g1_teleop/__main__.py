# Author: Codex (IIC)
"""Run the G1 locomotion terminal. The PC2 operator container defaults to real robot control."""

import argparse
import fcntl
import os
import select
import signal
import sys
import termios
import time
import tty
from contextlib import contextmanager, nullcontext
from functools import partial

from .control import (B0_ENTRY_FSM, CONFIRM_SECONDS, HANDOFF_POLL_SECONDS, LAB_RUN_FSM,
                      B0_FORWARD_SPEED, MAX_STRAIGHT_SPEED, MODES, RUN_IDS,
                      VELOCITY, WAIST_CONFIGURATION, Controller, EndSession, display_fsm)


def mode_menu(modes, mujoco=False):
    keys_by_mode = {}
    for key in sorted(modes):
        keys_by_mode.setdefault(modes[key], []).append(key)

    lines = [f"모드 선택   숫자 또는 v → {CONFIRM_SECONDS:g}초 안에 Enter · Esc 취소"]
    for (kind, value, label), keys in keys_by_mode.items():
        target = f"FSM {value}" if kind == "fsm" else f"균형 설정 {value}"
        name = label.partition(" · ")[0]
        lines.append(f"  {'/'.join(keys):<4}  {name} ({target})")
    if mujoco:
        lines.append("  8은 501 보행, 2는 802 기립 유지, v는 500 요청 후 기존 FSM 유지입니다.")
    else:
        lines.extend(["  4·5는 FSM 500/501에서 사용", f"  8번 사용 조건 · {WAIST_CONFIGURATION}"])
    return "\n".join(lines)


KEY_HELP = """
이동 키와 요청 방향 (기체 기준)
   u    i    o       전진하며 좌회전 / 전진 / 전진하며 우회전
   j    k    l       제자리 좌회전 / 정지 / 제자리 우회전
   m    ,    .       후진하며 우회전 / 후진 / 후진하며 좌회전
← / → = 소문자 j / l  ·  제자리 회전 요청 (vx=vy=0)
대문자 J / L (Shift+j / Shift+l)  ·  왼쪽 / 오른쪽 옆걸음 요청 (vx=yaw=0)
↑ / ↓ = i / ,  ·  전진 / 후진 요청 (vy=yaw=0)
q/z 속도 올림/내림
k 또는 Space 정지   Ctrl+C 정지 요청 후 종료   f 현재 모드   ? 전체 키"""

EXTRA_HELP = """I / < 순수 전진 / 후진 요청   U/O/M 및 > 회전 없는 대각선 이동 요청
w/x 직선·옆걸음 속도 올림/내림    e/c 회전 속도 올림/내림"""


class DryClient:
    def __init__(self, fsm=LAB_RUN_FSM, *, mujoco=False):
        self.fsm = fsm
        self.mujoco = mujoco

    def GetFsmId(self):
        return 0, self.fsm

    def SetFsmId(self, value):
        # The toggle is transient. The MuJoCo field profile also acknowledges 500 without switching.
        if value != 706 and not (self.mujoco and value == 500):
            self.fsm = value
        print(f"[모의] SetFsmId({value})", flush=True)
        return 0

    def SetBalanceMode(self, value):
        print(f"[모의] SetBalanceMode({value})", flush=True)
        return 0

    def SetSpeedMode(self, value):
        print(f"[모의] SetSpeedMode({value})", flush=True)
        return 0

    def Move(self, vx, vy, yaw):
        print(f"[모의] Move({vx}, {vy}, {yaw})", flush=True)
        return 0

    def StopMove(self):
        print("[모의] StopMove()", flush=True)
        return 0

    def SetVelocity(self, vx, vy, yaw, duration):
        print(f"[모의] SetVelocity({vx}, {vy}, {yaw}, {duration:.3f})", flush=True)
        return 0


def sdk_client():
    # Preview shares the Python DDS channel used to read its motor snapshot.
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

    client = LocoClient()
    client.SetTimeout(0.5)
    client.Init()
    return client


def discover(service, make_client=sdk_client):
    if service not in ("auto", "sport"):
        raise RuntimeError(f"{service} 서비스는 이 버전의 Unitree G1 LocoClient에서 지원하지 않습니다. "
                           "--service sport를 사용하세요.")
    client = make_client()
    failures = []
    for attempt in range(2):
        if attempt:
            time.sleep(0.25)  # Allow cold DDS endpoints time to match.
        try:
            code, fsm = client.GetFsmId()
            if code == 0 and type(fsm) is int and fsm >= 0:
                return client, "sport", fsm
            failures.append(f"sport GetFsmId code={code}, FSM={fsm!r}")
        except Exception as error:
            failures.append(f"sport GetFsmId: {error}")
    raise RuntimeError(" / ".join(failures))


def connect(domain, interface, service):
    from _g1_loco import connect as native_connect

    return discover(service, lambda: native_connect(domain, interface))


LIVE_LOCK = "/run/g1-tools/teleop.lock"


@contextmanager
def live_session_lock(mujoco=False):
    # Every docker exec in this container sees the same inode. Leave it in
    # place across sessions; closing the descriptor releases the kernel lock.
    with open(LIVE_LOCK, "a", encoding="ascii") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            target = "MuJoCo" if mujoco else "실기체"
            raise RuntimeError(f"이 컨테이너에서 다른 {target} 텔레옵이 실행 중입니다.") from error
        yield


class TerminalKeys:
    """Accept one fresh key or standard arrow. Consume reports and pasted text."""

    exit_key = "\x04"
    commands = b"kKqzwxecf?+-=!@#$ \r\n\x03\x04" + "".join((*VELOCITY, *MODES)).encode("ascii")
    arrows = {ord("A"): "i", ord("B"): ",", ord("C"): "l", ord("D"): "j"}
    arrow_timeout = 0.15
    arrow_prefixes = (b"\x1b", b"\x1b[", b"\x1bO")

    def __init__(self):
        self.state = "normal"
        self.sequence = b""
        self.arrow_started = 0.0
        self.clean_arrow = False
        self.mouse_bytes = 0

    def read_from(self, fd, repeat_key, motion_deadline=None):
        """Resolve a split arrow before dispatching its ESC byte as a stop."""
        data = os.read(fd, 4096)
        if self.state != "normal" or not data.startswith(b"\x1b"):
            return self.read(data, repeat_key)
        started = time.monotonic()
        deadline = started + self.arrow_timeout
        if motion_deadline is not None:
            deadline = min(deadline, motion_deadline)
        while True:
            prefix = data
            # A read can end halfway into the next copy of a held arrow.
            if (repeat_key and len(data) > 3 and data[:2] in self.arrow_prefixes[1:]
                    and self.arrows.get(data[2]) == repeat_key):
                full, tail = divmod(len(data), 3)
                if tail and data[:-tail] == data[:3] * full:
                    prefix = data[-tail:]
            if prefix not in self.arrow_prefixes:
                return self.read(data, repeat_key)
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0] or time.monotonic() >= deadline:
                self.read(prefix, repeat_key)  # Consume a late suffix without starting motion.
                self.clean_arrow = False
                self.arrow_started = started
                return "\x1b"
            fragment = os.read(fd, 4096)
            if fragment in (b"", b"\x03", b"\x04", b"k", b"K", b" "):
                return self.read(fragment, repeat_key)
            data += fragment

    def read(self, data, repeat_key=None):
        if not data:
            return self.exit_key
        # SSH may deliver several identical autorepeat arrows in one read.
        if (self.state == "normal" and repeat_key and len(data) > 3 and
                data[:2] in (b"\x1b[", b"\x1bO") and self.arrows.get(data[2]) == repeat_key and
                data == data[:3] * (len(data) // 3)):
            return repeat_key
        if len(data) > 1 and self.state == "normal" and all(byte in self.commands for byte in data):
            # A new stop/exit can arrive next to an old key while an RPC was
            # blocked. Never replay movement or mode changes from that buffer.
            if any(byte in (3, 4) for byte in data):
                return self.exit_key
            if any(byte in b"kK s" for byte in data):
                return " "
            if repeat_key and data == repeat_key.encode("ascii") * len(data):
                return repeat_key
            return "\x1b"
        now = time.monotonic()
        if self.state == "esc" and len(data) == 1 and data != b"O" and data[0] in self.commands:
            if now - self.arrow_started > self.arrow_timeout:
                self.state = "normal"  # Independent key after a standalone Esc; O can start an SS3 suffix.
        stop = False
        for i, byte in enumerate(data):
            if self.state == "paste":
                self.sequence = (self.sequence + bytes([byte]))[-6:]
                if self.sequence == b"\x1b[201~":
                    self.state = "normal"
            elif self.state == "string":
                self.sequence = (self.sequence + bytes([byte]))[-2:]
                if byte in (7, 0x9c) or self.sequence == b"\x1b\\":
                    self.state = "normal"
            elif self.state == "mouse":
                self.mouse_bytes -= 1
                if self.mouse_bytes == 0:
                    self.state = "normal"
            elif byte in (0x9d, 0x90, 0x98, 0x9e, 0x9f):
                self.state = "string"
                self.sequence = b""
            elif byte == 0x9b:
                self.state = "csi"
                self.sequence = b""
                self.clean_arrow = False
            elif byte == 27:
                self.clean_arrow = i == 0
                self.arrow_started = now
                self.state = "esc"
                self.sequence = b""
            elif self.state == "esc":
                if byte in b"[O":
                    self.state = "csi" if byte == ord("[") else "ss3"
                elif byte in b"]PX^_":
                    self.state = "string"
                elif 0x20 <= byte <= 0x2f:
                    self.state = "esc-intermediate"
                else:
                    self.state = "normal"
            elif self.state == "esc-intermediate":
                if 0x30 <= byte <= 0x7e:
                    self.state = "normal"
            elif self.state in ("csi", "ss3"):
                if 0x40 <= byte <= 0x7e:
                    if (byte in self.arrows and not self.sequence and self.clean_arrow
                            and i == len(data) - 1 and now - self.arrow_started <= self.arrow_timeout):
                        self.state = "normal"
                        return self.arrows[byte]
                    if byte == ord("M") and self.state == "csi" and not self.sequence:
                        self.state = "mouse"
                        self.mouse_bytes = 3
                        continue
                    if byte == ord("~") and self.sequence == b"200":
                        self.state = "paste"
                        self.sequence = b""
                    else:
                        self.state = "normal"
                else:
                    self.sequence = (self.sequence + bytes([byte]))[:4]
            elif len(data) == 1 and byte in self.commands:
                return self.exit_key if byte in (3, 4) else chr(byte)
            elif byte in (3, 4):
                return self.exit_key
            elif byte in b"kK " or (len(data) > 1 and b"s" in self.commands and byte in b"sS"):
                stop = True
        if stop:
            return " "
        return "\x1b"  # Cancel any pending mode when input is ambiguous.


@contextmanager
def keyboard_terminal(fd, on_signal):
    saved = termios.tcgetattr(fd)
    previous = {}

    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGTSTP):
            previous[sig] = signal.signal(sig, on_signal)
        tty.setcbreak(fd, termios.TCSAFLUSH)
        # Request bracketed paste from compatible terminals.
        sys.stdout.write("\x1b[?2004h")
        sys.stdout.flush()
        yield
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSAFLUSH, saved)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            sys.stdout.write("\x1b[?2004l")
            sys.stdout.flush()


def poll_queued(fd, keys, repeat_key, pending=None, motion_deadline=None):
    """Keep stops or one repeat of current motion, never a buffered direction change."""
    if pending == keys.exit_key:
        return pending
    if pending in VELOCITY and pending != repeat_key:
        pending = "\x1b"
    while select.select([fd], [], [], 0)[0]:
        # Once a stop is queued, only consume bytes that are already available.
        deadline = time.monotonic() if pending == " " else motion_deadline
        key = keys.read_from(fd, repeat_key, deadline)
        if key == keys.exit_key:
            return key
        keys.clean_arrow = False  # A queued arrow prefix must stay stale.
        # A queued s can stop the current gait but cannot request a handoff.
        if key in ("k", "K", " ", "s"):
            pending = " "
        elif pending != " ":
            if key != repeat_key:
                pending = "\x1b"
            elif pending is None:
                pending = key
    return pending


def show(message, prefix=""):
    if message:
        print(prefix + message.replace("\n", "\n" + prefix), flush=True)


def interact(controller, *, live=False):
    fd = sys.stdin.fileno()
    keys = TerminalKeys()
    b0 = live and not controller.mujoco and controller.stair_factory is not None
    if not controller.mujoco:
        keys.commands += b"sbn" if b0 else b"s"
    prefix = "[모의] "
    if live:
        prefix = "[MuJoCo] " if controller.mujoco else "[실기체] "
    pending = None

    def input_waiting():
        return bool(select.select([fd], [], [], 0)[0])

    def cancel_requested():
        nonlocal pending
        # A repeat during GetFsmId may renew this direction. A stop takes priority.
        # Neither a held mode key nor a second Enter may cross a handoff.
        repeat = key if not b0 or key in VELOCITY else None
        pending = poll_queued(fd, keys, repeat, pending, controller.active_input_deadline)
        return pending is not None and pending != key

    def request_exit(_signum, _frame):
        # The SDK catches exceptions inside its RPC wait. Latch Ctrl+C instead,
        # and let any ongoing send/receive finish before sending the final zero.
        controller.exit_requested = True

    help_text = mode_menu(controller.modes, controller.mujoco) + KEY_HELP
    extra_help = EXTRA_HELP
    if not controller.mujoco:
        if b0:
            action = ("i/↑ 연속 전진 · 정지 후 n → Enter 한 단 시도 · 단차 자동 추정" if controller.rise_cm is None else
                      f"한 단 실험 {controller.rise_cm:g} cm · 정지 확인 후 매번 n → Enter · i/↑ 중단 · 접지 미확인")
            help_text += ("\nB0 계단 모드 · B12750 정책 · 거치대 지지 시험용 · 이전 인계 직후 낙상 보고 · 자립 보행 미검증 · 물리 조종기 필수"
                          f"\nWalkRun FSM {B0_ENTRY_FSM}에서 s · 내장 보행 정지 요청 후 B0 정책 선택 · 모터 인계 없음"
                          "\n준비 안내가 나오면 이동 키를 놓고 표준 직립 확인 후 Enter로 모터 제어권 인계"
                          f"\n인계 후 B0 속도 0으로 관절 목표 갱신 · 추론 50 Hz / 송신 200 Hz 분리 · {action}"
                          f"\nB0 전진 기본 입력 {B0_FORWARD_SPEED:.2f} m/s · 양발 접지 직접 확인 필요"
                          f"\nB0에서 k/Space 속도 0 요청 · 정지 보장 없음 · f 상태 · 정지 후 b 또는 8 → Enter로 FSM {B0_ENTRY_FSM} 복귀 요청"
                          "\nB0 종료 후 이미 내장 보행 정적 상태이면 b로 내장 보행 입력 복귀"
                          "\nB0에서 Ctrl+C는 관절 목표 전송을 종료합니다. 균형은 자동 복구되지 않습니다.")
        else:
            help_text += "\ns 정지"
        help_text += "\n속도 요청 수락은 보행 서비스의 응답입니다. 실제 발걸음과 회전은 현장에서 확인하세요."
        extra_help += "\n!/@/#/$ Run(801/802) 속도 상한 0/1/2/3"
    if controller.timed_velocity:
        help_text += "\nSetVelocity · 입력 기한 안에서 최대 10 Hz로 남은 유효시간을 갱신합니다."
    else:
        help_text += "\nUnitree Move · 새 키와 누르고 있는 키의 반복 입력에만 전송합니다 (최대 10 Hz)."
    help_text += "\n마지막 키 입력 후 1초에 정지를 요청합니다."
    with keyboard_terminal(fd, request_exit):
        try:
            show(help_text + "\n" + controller.speed_summary(), prefix)
            show("준비 · 8 → Enter로 501 선택, i 전진, k 정지" if controller.mujoco else "준비 · i 전진, k 정지", prefix)
            if live and not controller.mujoco:
                show("키 입력이 기체로 전송됩니다. 802 내장 보행기는 팔을 흔들 수 있습니다.", prefix)
            while not controller.exit_requested:
                if pending is None:
                    received_at = time.monotonic()
                    message = controller.tick(input_waiting)
                    if controller.exit_requested:
                        break
                    if message is not None:
                        pending = poll_queued(fd, keys, controller.moving_key,
                                              motion_deadline=controller.active_input_deadline)
                        show(message, prefix)
                if pending is None:
                    wait = 0.05
                    if b0 and controller.in_s_mode and controller.stairs.phase == "entering":
                        wait = HANDOFF_POLL_SECONDS
                    deadline = controller.active_input_deadline
                    if deadline is not None:
                        wait = max(0.0, min(wait, deadline - time.monotonic()))
                    if not select.select([fd], [], [], wait)[0]:
                        continue
                    received_at = time.monotonic()
                    pending = keys.read_from(fd, controller.moving_key, deadline)
                key, pending = pending, None
                if key == keys.exit_key or controller.exit_requested:
                    break
                started = time.monotonic()
                message = controller.handle("\x1b" if key == "?" else key, received_at=received_at,
                                            cancel_requested=cancel_requested)
                if controller.exit_requested:
                    break
                if (b0 and key in ("\r", "\n") and controller.in_s_mode
                        and controller.stairs.phase == "entering"):
                    # Do not put terminal flushing or escape-sequence decoding
                    # between the switch RPC and the first ownership check.
                    message = controller.tick() or message
                if (b0 and controller.in_s_mode and controller.stairs.phase in ("preparing", "ready")
                        and key in ("s", "f")):
                    from g1stairs.camera import keepalive
                    try:
                        camera = keepalive.describe(keepalive.status())
                    except (OSError, KeyError, TypeError, ValueError) as error:
                        camera = f"카메라 상태 표시 실패 · {error}"
                    message = "\n".join(filter(None, (message, camera)))
                pending = poll_queued(fd, keys, controller.moving_key, pending, controller.active_input_deadline)
                received_at = started  # An input waiting after the RPC may be this old.
                show(message, prefix)
                if key == "?":
                    show(help_text + "\n" + controller.speed_summary(), prefix)
                    show(extra_help, prefix)
        finally:
            show(controller.close(force_stop=live), prefix)


def main(argv=None):
    mujoco = os.environ.get("G1_TELEOP_TARGET") == "mujoco"
    interface = "lo" if mujoco else "eth0"
    parser = argparse.ArgumentParser(prog="g1 teleop",
                                     description=("MuJoCo G1 키보드 조종 (컨테이너 내부 lo, DDS 도메인 0)" if mujoco else
                                                  "실기체 G1 키보드 조종 (연구실 PC2 기본 eth0, DDS 도메인 0)"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", dest="operation", action="store_const", const="control", help=argparse.SUPPRESS)
    mode.add_argument("--status", dest="operation", action="store_const", const="status",
                      help="연결된 G1의 FSM·보행 상태·서비스 API 버전을 읽고 종료")
    mode.add_argument("--feedback", dest="operation", action="store_const", const="feedback",
                      help="이동 중 G1 오도메트리 위치·속도 수신 (읽기 전용)")
    mode.add_argument("--preview", dest="operation", action="store_const", const="preview",
                      help="시작 시 FSM·모터 상태를 읽고 키 입력은 메모리에서 연습")
    mode.add_argument("--dry-run", dest="operation", action="store_const", const="dry-run",
                      help="기체 연결 없이 키 입력만 연습")
    mode.add_argument("--stairs", dest="operation", choices=("up", "down"),
                      help="B0 계단 상행·하행 연습 (로컬 MuJoCo 전용, 실기 차단)")
    parser.add_argument("--single-step", type=float, metavar="CM",
                        help="선택 사항 · GPU B0를 실측 단높이(cm) 한 단 전용으로 제한. 기본 s에서 i 연속 / n → Enter 한 단")
    parser.add_argument("--stair-start", type=int, metavar="1..100",
                        help="계단 모드의 고정 출발 조건 번호 (기본 1)")
    parser.add_argument("--interface", default=interface, metavar="NIC", help=f"G1 연결 인터페이스 (기본 {interface})")
    parser.add_argument("--domain", type=int, default=0, help="보행 SDK DDS 도메인 ID (기본 0)")
    parser.add_argument("--service", choices=("auto", "sport"), default="auto",
                        help="공식 G1 LocoClient 서비스 sport (기본 auto와 동일). 구형 loco는 지원하지 않습니다.")
    parser.add_argument("--run-fsm", type=int, choices=RUN_IDS,
                        help=argparse.SUPPRESS if mujoco else "2번 키로 요청할 Run ID (기본: 시작 시 확인된 801/802, 그 외에는 연구실 802)")
    # Compatibility with commands printed by earlier releases.
    parser.add_argument("--waist-3dof", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--timed-velocity", action="store_true",
                        help="이전 SetVelocity 방식으로 남은 유효시간을 갱신 (기본: Unitree Move / StopMove)")
    parser.add_argument("--straight-speed", type=float, metavar="M/S",
                        help=f"직진·후진의 속도 크기만 고정 (0 초과~{MAX_STRAIGHT_SPEED:.2f} m/s). "
                             f"생략하면 기본 {MAX_STRAIGHT_SPEED:.2f} m/s에 선속도 배율 적용 "
                             f"(상한 {MAX_STRAIGHT_SPEED:.2f} m/s)")
    args = parser.parse_args(argv)
    if args.single_step is not None:
        if (mujoco or args.operation not in (None, "control") or os.environ.get("G1_B0_BACKEND") != "cuda"
                or not 10 <= args.single_step <= 20):
            parser.error("--single-step은 GPU 실기 B0 전용입니다. 실측 단높이 10~20 cm를 입력하세요.")
    # Dispatch before the live session lock, DDS discovery or any SDK client.
    if args.operation in ("up", "down"):
        if not mujoco:
            parser.error("--stairs는 로컬 MuJoCo 전용입니다.")
        if (args.run_fsm is not None or args.straight_speed is not None or args.timed_velocity
                or args.waist_3dof or args.interface != "lo" or args.domain or args.service != "auto"):
            parser.error("계단 모드는 --stair-start만 함께 사용할 수 있습니다.")
        index = 1 if args.stair_start is None else args.stair_start
        if not 1 <= index <= 100:
            parser.error("--stair-start는 1~100입니다.")
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            parser.error("계단 모드에는 대화형 TTY가 필요합니다.")
        try:
            from b0_stairs import run
            return run(args.operation, index, TerminalKeys(), keyboard_terminal)
        except (ImportError, OSError, RuntimeError, ValueError, AssertionError, termios.error) as error:
            print(f"[MuJoCo B0] 계단 모드 중단 · {error}", file=sys.stderr)
            return 1
    if args.stair_start is not None:
        parser.error("--stair-start는 --stairs 전용입니다.")
    if mujoco and args.interface == "eth0":
        # Accept the physical PC2 command while keeping DDS on container loopback.
        args.interface = "lo"
    if mujoco and (args.interface != "lo" or args.domain != 0):
        parser.error("MuJoCo 연결은 컨테이너 내부 lo, DDS 도메인 0을 사용합니다.")
    if mujoco and args.run_fsm is not None:
        parser.error("--run-fsm은 실기체 Run 모드용입니다.")
    operation = args.operation or "control"
    target_prefix = "[MuJoCo] " if mujoco else ""
    live = operation == "control"
    read_only = operation in ("status", "feedback")
    if operation != "dry-run" and not args.interface:
        parser.error("--interface에 유효한 NIC 이름을 입력하세요.")
    if args.domain < 0:
        parser.error("--domain은 0 이상의 정수여야 합니다.")
    if args.timed_velocity and read_only:
        parser.error("--timed-velocity는 방향 키를 사용하는 모드에서만 적용됩니다.")
    if args.straight_speed is not None:
        if not 0 < args.straight_speed <= MAX_STRAIGHT_SPEED:
            parser.error(f"--straight-speed는 0보다 크고 {MAX_STRAIGHT_SPEED:.2f} m/s 이하여야 합니다.")
        if read_only:
            parser.error("--straight-speed는 방향 키를 사용하는 모드에서만 적용됩니다.")
    if not read_only and not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("키보드 제어에는 대화형 TTY가 필요합니다. Docker에서는 -it를 사용하세요.")
    try:
        if operation == "feedback":
            from .feedback import watch_odometry
            if mujoco:
                show("컨테이너 내부 보행 피드백", target_prefix)
            watch_odometry(args.interface, args.domain)
            return 0
        with live_session_lock(mujoco) if live else nullcontext():
            if operation != "dry-run":
                network = f"NIC={args.interface} · DDS domain={args.domain}"
                try:
                    if operation == "preview":
                        from .preview import read_robot_snapshot
                        service, fsm, motors = read_robot_snapshot(
                            args.interface, args.domain, args.service, discover)
                    else:
                        client, service, fsm = connect(args.domain, args.interface, args.service)
                except Exception as error:
                    raise RuntimeError(f"{network} · service={args.service} · {error}") from error
                show(f"현재 FSM={display_fsm(fsm)} · {network} · service={service}",
                     target_prefix + ("[시작 시점 실측] " if operation == "preview" else ""))
                if operation == "preview":
                    show(f"모터 상태 · {motors}", target_prefix + "[시작 시점 실측] ")
                    show("FSM과 모터 상태는 시작 시점에만 읽었습니다. 지금부터 키 입력과 f 조회는 모두 모의 실행입니다.")
                    client = DryClient(fsm, mujoco=mujoco)
                if operation == "status":
                    if mujoco:
                        show("위 FSM은 PC2 호환 번호입니다. g1-sim status의 native_state에서 공개 제어기 상태를 확인하세요.", target_prefix)
                    from .services import motion_service_details
                    from .status import status_details
                    show(status_details(client), target_prefix)
                    show(motion_service_details(client), target_prefix)
                    return 0
            else:
                client = DryClient(4, mujoco=True) if mujoco else DryClient()
                fsm = client.fsm
                show(f"오프라인 모의 제어 · 초기 FSM={display_fsm(fsm)}")
            default_run = fsm if fsm in RUN_IDS else LAB_RUN_FSM
            stair_factory = None
            if live and not mujoco and os.environ.get("G1_B0_BACKEND") == "cuda":
                from .stair_session import StairSession
                stair_factory = partial(StairSession, args.interface, args.domain, rise_cm=args.single_step)

            controller = Controller(client, run_fsm=args.run_fsm or default_run, stair_factory=stair_factory,
                                    straight_speed=args.straight_speed, timed_velocity=args.timed_velocity, mujoco=mujoco,
                                    rise_cm=args.single_step)
            interact(controller, live=live)
    except EndSession:
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ImportError, RuntimeError, termios.error) as error:
        print(f"텔레오퍼레이션 오류: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
