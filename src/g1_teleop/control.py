# Author: Codex (IIC)
"""Operator-selected G1 locomotion and B0 UserCtrl. All durations are in seconds."""

import math
import time


# LocoClient.Move(..., continous_move=False) uses a one-second SetVelocity.
# Keep that upper bound on the robot even if the terminal session disappears.
PULSE_SECONDS = 1.0
REPEAT_INTERVAL = 0.1
HANDOFF_POLL_SECONDS = 0.01
CONFIRM_SECONDS = 4.0
# Unitree's example forward speed is also the operator's pure-x limit.
MAX_STRAIGHT_SPEED = 0.30
# U346 trained at 0.45–0.55 m/s. Match the U346 + F200 reference input.
B0_FORWARD_SPEED = 0.50
# ROS 2 teleop_twist_keyboard's planar keys. Axes: forward (m/s), left (m/s),
# left turn (rad/s).
VELOCITY = {
    "u": (0.15, 0.0, 0.3), "i": (MAX_STRAIGHT_SPEED, 0.0, 0.0), "o": (0.15, 0.0, -0.3),
    "j": (0.0, 0.0, 0.3),                           "l": (0.0, 0.0, -0.3),
    "m": (-0.15, 0.0, -0.3), ",": (-MAX_STRAIGHT_SPEED, 0.0, 0.0), ".": (-0.15, 0.0, 0.3),
    "U": (0.15, 0.10, 0.0), "I": (MAX_STRAIGHT_SPEED, 0.0, 0.0), "O": (0.15, -0.10, 0.0),
    "J": (0.0, 0.10, 0.0),                           "L": (0.0, -0.10, 0.0),
    "M": (-0.15, 0.10, 0.0), "<": (-MAX_STRAIGHT_SPEED, 0.0, 0.0), ">": (-0.15, -0.10, 0.0),
}
SPEED_FACTORS = {
    "q": (1.1, 1.1), "z": (0.9, 0.9),
    "w": (1.1, 1.0), "x": (0.9, 1.0),
    "e": (1.0, 1.1), "c": (1.0, 0.9),
}
RUN_IDS = (801, 802)
LAB_RUN_FSM = 802  # Reported by GetFsmId on the lab G1.
# UserCtrl entry on this 29-axis PC2 uses the operator-selected WalkRun gait.
B0_ENTRY_FSM = LAB_RUN_FSM


def run_mode(fsm):
    return ("fsm", fsm, f"Run 보행 · FSM {fsm}")


# An explicit Enter confirms the selected request. Never interpret an arbitrary
# integer or a repeated key as an FSM command.
WAIST_CONFIGURATION = "허리 고정구 제거 및 Explore 앱 허리 모터 잠금 해제 확인"
MODES = {
    "1": ("fsm", 4, "잠금 기립 · 균형 제어 없음 · 기체 지지 확인"),
    "2": run_mode(LAB_RUN_FSM),
    "3": ("fsm", 2, "위치 제어 쪼그림 · 균형 제어 없음 · 기체 지지 확인"),
    "4": ("balance", 0, "균형 기립 · 정지·안정 시 제자리걸음 해제"),
    "5": ("balance", 1, "연속 제자리걸음 · 속도 0에서도 발 디딤"),
    "6": ("fsm", 706, "균형 쪼그림 ↔ 기립 전환 · 현재 자세 확인"),
    "7": ("fsm", 3, "의자에 앉기 · 의자 위치와 기체 지지 확인"),
    "8": ("fsm", 501, f"허리 3자유도 보행 · {WAIST_CONFIGURATION}"),
    "9": ("fsm", 3, "의자에 앉기 · 의자 위치와 기체 지지 확인"),
    "v": ("fsm", 500, "일반 보행 · Unitree SDK Start의 FSM 500"),
    "0": ("fsm", 1, "댐핑 · 균형 제어가 해제되므로 기체 지지 확인"),
}

# Use the PC2 key-to-SDK mapping for the controllers provided by this MuJoCo world.
MUJOCO_MODE_LABELS = {
    "0": "공개 제어기 Passive · 관절에 감쇠만 적용합니다.",
    "1": "공개 제어기 FixStand · 설정 파일의 기립 자세로 전환합니다.",
    "2": "Run · 속도 요청을 수락하고 제자리에 서 있습니다.",
    "v": "일반 보행 요청 · 500 요청을 수락하고 기존 FSM을 유지합니다.",
    "8": "공개 제어기 Velocity · PC2 요청 501, RL Lab 내부 상태 3",
}
MUJOCO_WALK_HINT = "MuJoCo에서 걸으려면 8 → Enter로 501을 선택하세요."


# Unitree SetSpeedMode selects a running-mode upper limit, independent of the
# velocities in individual SetVelocity requests. No speed setting is sent at startup.
SPEED_LIMITS = {"!": (0, 1.0), "@": (1, 2.0), "#": (2, 2.7), "$": (3, 3.0)}
GAIT_IDS = (*RUN_IDS, 500, 501)

FSM_NAMES = {
    value: label.partition(" · ")[0] for kind, value, label in MODES.values() if kind == "fsm"
}
FSM_NAMES.update({0: "제로 토크", 801: "Run 보행", 1000: "사용자 제어"})


def display_fsm(value):
    name = FSM_NAMES.get(value)
    return f"{value} ({name})" if name else str(value)


class EndSession(BaseException):
    """Leave the input loop after a deferred terminal signal."""


class Controller:
    """Dispatch one fresh key at a time. Merely constructing this class sends nothing."""

    # Keep the waist_3dof keyword for older callers.
    def __init__(self, client, *, waist_3dof=False, run_fsm=LAB_RUN_FSM, straight_speed=None,
                 timed_velocity=False, clock=time.monotonic, mujoco=False, stair_factory=None, rise_cm=None):
        self.rise_cm = rise_cm
        self.b0_scale = 1.
        if type(run_fsm) is not int or run_fsm not in RUN_IDS:
            raise ValueError(f"지원하지 않는 Run FSM: {run_fsm}")
        if straight_speed is not None and not 0 < straight_speed <= MAX_STRAIGHT_SPEED:
            raise ValueError(f"--straight-speed는 0보다 크고 {MAX_STRAIGHT_SPEED:.2f} m/s 이하여야 합니다.")
        self.straight_speed = straight_speed
        self.timed_velocity = timed_velocity
        self.modes = {**MODES, "2": run_mode(run_fsm)}
        self.mujoco = mujoco
        if mujoco:
            self.modes = {key: (*self.modes[key][:2], label) for key, label in MUJOCO_MODE_LABELS.items()}
        self.client = client
        self.clock = clock
        self.linear_scale = self.turn_scale = 1.0
        self.exit_requested = False
        self._last_move_sent = 0.0
        self._last_motion_check = 0.0
        self._last_stop_at = None
        self._moving_key = None
        self._motion_fsm = None
        self._velocity = (0.0, 0.0, 0.0)
        self._motion_deadline = 0.0
        self._input_count = 0
        self._accepted_count = 0
        self._pending = None
        self._confirm_deadline = 0.0
        self._awaiting_fsm = None
        self._blocked_motion = None
        self._blocked_motion_deadline = 0.0
        self.stair_hold = False
        self._handoff = False
        self.stair_factory = None if mujoco else stair_factory
        self.stairs = None
        self._next_check = self._switch_timeout = 0.

    @property
    def moving_key(self):
        if self.stairs is not None:
            return "i" if self.stairs.deadline and not self.stairs.step_busy else None
        return self._moving_key

    @property
    def in_s_mode(self):
        return self.stairs is not None

    @property
    def active_input_deadline(self):
        if self.stairs is not None:
            return self.stairs.deadline or None
        return self._motion_deadline if self._moving_key is not None else None

    @staticmethod
    def _check(operation, code):
        if type(code) is not int or code != 0:
            raise RuntimeError(f"{operation} RPC code={code}")

    def _fsm(self):
        code, value = self.client.GetFsmId()
        # A signal during GetFsmId invalidates the key that triggered the read.
        if self.exit_requested:
            raise EndSession()
        self._check("GetFsmId", code)
        if type(value) is not int or value < 0:
            raise RuntimeError(f"GetFsmId 응답에 유효한 ID가 없습니다: {value!r}")
        if value == self._awaiting_fsm:
            self._awaiting_fsm = None
        return value

    def _stop(self, force=False):
        if force or self._moving_key:
            self._last_stop_at = self.clock()
            if self.timed_velocity:
                self._check("SetVelocity(0)", self.client.SetVelocity(0.0, 0.0, 0.0, PULSE_SECONDS))
            else:
                self._check("StopMove", self.client.StopMove())
        self._moving_key = None
        summary = (f" · 이동 입력 {self._input_count}회 · 속도 RPC 수락 {self._accepted_count}회"
                   if self._input_count else "")
        self._input_count = self._accepted_count = 0
        return summary

    def _fault(self, error):
        self._pending = None
        self._blocked_motion = None
        try:
            self._stop()
        except Exception as stop_error:
            self._moving_key = None
            self._input_count = self._accepted_count = 0
            return f"RPC 오류: {error}. 속도 0 응답도 확인하지 못했습니다: {stop_error}. 조종기를 확인하세요."
        if self.stair_hold and self._handoff:
            return f"제어권 확인 실패 · {error} · f 상태 조회 · 물리 조종기 확인"
        if self.stair_hold:
            return f"RPC 오류: {error} · 입력 잠금 유지 · f 상태 확인 후 k 정지 재요청"
        return f"RPC 오류: {error}. 직전 명령을 중단했습니다. 다음 입력에서 기체 상태를 다시 확인합니다."

    @property
    def effective_straight_speed(self):
        if self.straight_speed is not None:
            return self.straight_speed
        return min(VELOCITY["i"][0] * self.linear_scale, MAX_STRAIGHT_SPEED)

    @property
    def b0_speed(self):
        if self.straight_speed is not None:
            return self.straight_speed
        return B0_FORWARD_SPEED * self.b0_scale

    def speed_summary(self):
        scales = f"선속도 {self.linear_scale:g}배 · 회전 {self.turn_scale:g}배"
        if self.stairs is not None:
            return f"B0 전진 설정 {self.b0_speed:.3f} m/s · 상한 {B0_FORWARD_SPEED:.2f} m/s"
        if self.straight_speed is not None:
            return f"{scales} · 직진·후진 고정 속도 ±{self.effective_straight_speed:.3f} m/s"
        return (f"{scales} · 직진·후진 ±{self.effective_straight_speed:.3f} m/s "
                f"(상한 {MAX_STRAIGHT_SPEED:.3f} m/s)")

    def _status(self, current):
        text = f"현재 FSM={display_fsm(current)} · {self.speed_summary()}"
        if self.stairs is not None:
            status = self.stairs.blocked or self.stairs.status
            text += f" · B0 {self.stairs.phase} · {status}"
            text += f" · {self.stairs.step_status}"
        if self._awaiting_fsm is not None:
            text += f" · 요청한 FSM {self._awaiting_fsm} 진입 미확인"
        return text

    def _check_mode(self, current, allowed_modes, hint):
        if self._awaiting_fsm is not None:
            return self._status(current)
        if current not in allowed_modes:
            return f"현재 FSM={current}. {hint}"
        return None

    def _confirm(self, selected, cancel_requested):
        kind, value, label = self.modes[selected]
        current = self._fsm()
        # GetFsmId can block while the operator presses stop or the selection expires.
        if cancel_requested is not None and cancel_requested():
            return "모드 선택을 취소했습니다."
        if self.clock() >= self._confirm_deadline:
            return "모드 선택 시간이 지났습니다."
        if current == 1000:
            return "FSM 1000(사용자 제어)입니다. 내장 보행기 명령을 전송하지 않았습니다."
        if kind == "balance":
            blocked = self._check_mode(current, (500, 501),
                                       "제자리걸음 설정은 Walk Motion(500/501)에서 사용하세요.")
            if blocked:
                return blocked
            self._check("SetBalanceMode", self.client.SetBalanceMode(value))
            return f"보행 설정 요청 수락: {label} (SetBalanceMode={value}). 실제 발 디딤을 확인하세요."

        if value in GAIT_IDS and current == value and self._awaiting_fsm is None:
            return self._status(current)
        # Remember the request even when its acknowledgment is lost.
        self._awaiting_fsm = value
        code = self.client.SetFsmId(value)
        if self.mujoco and code == 3204:  # Explicit parameter rejection from the simulation service.
            self._awaiting_fsm = None
            message = f"FSM {value} 전환 거절 (RPC 3204). f로 현재 모드를 확인하세요."
            if value in (4, 501, 802):
                message += " 로봇이 넘어졌으면 다른 컨테이너 셸에서 g1-sim reset으로 시작 자세를 복원하세요."
            return message
        self._check("SetFsmId", code)
        if value == 706:
            # This is a toggle, so never retry it automatically. Re-select a
            # gait after the robot settles if the transient ID was not observed.
            return f"{label} 요청 수락. 자세를 확인하고 이동할 보행 모드를 선택하세요."
        return f"FSM {value} 요청 수락 · {self._status(self._fsm())}"

    def _move(self, key, received_at, cancel_requested):
        now = self.clock()
        if self._last_stop_at is not None and received_at < self._last_stop_at:
            return None  # A queued key from before StopMove cannot restart motion.
        deadline = min(now, received_at) + PULSE_SECONDS
        if key == self._moving_key and deadline < self._motion_deadline and now < self._motion_deadline:
            return None  # A buffered repeat cannot supersede a newer input.
        if now >= deadline:
            self._stop()
            return "이동 입력 시간이 만료되었습니다. 키를 다시 누르세요."
        if not self.timed_velocity and key == self._moving_key and deadline == self._motion_deadline:
            # Replaying the same event would start a new full SDK Move pulse.
            return None
        vx, vy, yaw = VELOCITY[key]
        velocity = (vx * self.linear_scale, vy * self.linear_scale, yaw * self.turn_scale)
        if vy == 0 and yaw == 0:
            velocity = (math.copysign(self.effective_straight_speed, vx), 0.0, 0.0)
        self._input_count += 1
        if key == self._moving_key and now - self._last_move_sent < REPEAT_INTERVAL:
            self._motion_deadline = deadline
            self._velocity = velocity
            return None
        return self._update_motion(key, deadline, velocity=velocity, cancel_requested=cancel_requested)

    def _update_motion(self, key, deadline, *, velocity=None, cancel_requested=None):
        current = self._fsm()
        walk_hint = (MUJOCO_WALK_HINT if self.mujoco else
                     "보행 모드를 선택하세요. 일반 보행(500)은 v, 허리 3자유도 보행(501)은 8, "
                     "Run은 메뉴의 ID를 확인하고 2를 누른 뒤 Enter로 확인하세요.")
        blocked = self._check_mode(current, (501, 802) if self.mujoco else GAIT_IDS, walk_hint)
        if blocked:
            self._stop()
            if self.mujoco and self._awaiting_fsm is None:
                # A terminal sends repeats without a key-up event. Always read the
                # current FSM; suppress only the hint for the same input burst.
                motion = (key, current)
                repeat = self._blocked_motion == motion and self.clock() < self._blocked_motion_deadline
                self._blocked_motion = motion
                self._blocked_motion_deadline = deadline
                if repeat:
                    return None
            return blocked
        self._blocked_motion = None
        if self._moving_key is not None and current != self._motion_fsm:
            self._stop()
            return f"보행 모드가 FSM {current}로 바뀌어 속도 0을 요청했습니다."
        # Check time after polling the TTY as both the poll and the FSM RPC can be delayed.
        cancelled = cancel_requested is not None and cancel_requested()
        now = self.clock()
        duration = deadline - now
        if duration <= 0:
            self._stop()
            return "상태 조회 중 이동 입력 시간이 만료되었습니다. 키를 다시 누르세요."
        if cancelled:
            return None  # The terminal will handle the queued stop or exit next.
        self._last_motion_check = now
        if velocity is None and not self.timed_velocity:
            return None  # Stock Move starts a new one-second pulse on every call.
        # The request may reach the server even if the reply is lost.
        repeated = key == self._moving_key
        self._moving_key = key
        self._motion_fsm = current
        self._motion_deadline = deadline
        self._last_move_sent = now
        if velocity is not None:
            self._velocity = velocity
        vx, vy, yaw = self._velocity
        if self.exit_requested:
            raise EndSession()
        if self.timed_velocity:
            self._check("SetVelocity(7105)", self.client.SetVelocity(vx, vy, yaw, duration))
        else:
            self._check("Move(7105)", self.client.Move(vx, vy, yaw))
        self._accepted_count += 1
        if not repeated:
            if self.timed_velocity:
                operation, timing = "SetVelocity(7105)", f"{duration:.2f}초"
            else:
                remaining = max(0.0, deadline - self.clock())
                operation, timing = "Move(7105)", f"SDK 명령 1초 · 입력 만료까지 {remaining:.2f}초"
            message = (f"{operation} 수락 · FSM={current} · "
                       f"vx={vx:.3f} vy={vy:.3f} m/s yaw={yaw:.3f} rad/s · {timing}")
            if self.mujoco and current == 802:
                message += "\nMuJoCo의 802는 기립 자세를 유지합니다. " + MUJOCO_WALK_HINT
            elif current in RUN_IDS:
                message += f"\n{current}(Run)에서 발걸음이 없으면 k로 정지하세요. 속도 응답만으로 실제 이동을 확인할 수 없습니다."
            return message
        return None

    def _adjust_speed(self, key):
        if key in SPEED_FACTORS:
            linear_factor, turn_factor = SPEED_FACTORS[key]
            linear = self.linear_scale * linear_factor
            turn = self.turn_scale * turn_factor
        else:
            change = -0.25 if key == "-" else 0.25
            linear = self.linear_scale + change
            turn = self.turn_scale + change
        self.linear_scale = min(2.0, max(0.5, linear))
        self.turn_scale = min(2.0, max(0.5, turn))
        return self.speed_summary() + " · 다음 이동 입력부터 적용합니다."

    def _static_gait(self, allowed):
        code, mode = self.client.GetFsmMode()
        self._check("GetFsmMode", code)
        current = self._fsm()
        if type(mode) is not int or mode != 0 or current not in allowed:
            raise RuntimeError(f"정적 상태 이탈 · FSM={current} · mode={mode}")
        return current

    def _finish_stairs(self, *, revoke=False):
        job, self.stairs = self.stairs, None
        self._pending = None
        if job is not None:
            if revoke:
                job.revoke()
            job.close()
        self._last_stop_at = self.clock()

    def _abort_stairs(self, reason):
        phase = self.stairs.phase
        self._finish_stairs(revoke=True)
        if phase == "entering":
            return (f"B0 인계 미확인 · {reason} · B0 모터 송신 시작 전 · 물리 조종기 확인"
                    " · f 상태 조회 · 내장 보행 정지 상태에서 b로 입력 복귀")
        if self._handoff:
            return (f"B0 송신 중단 · FSM 1000 확인 이후 · {reason} · 제어권·정지 미확인"
                    " · 물리 조종기 확인 · f 상태 조회")
        return f"B0 준비 실패 · {reason} · 인계 요청 없음 · 내장 보행 정지 상태에서 b로 입력 복귀"

    def _request_stairs(self, cancel_requested):
        self._pending = self._blocked_motion = None
        previous = self._motion_fsm if self._moving_key else None
        self._moving_key = self._motion_fsm = None
        self._motion_deadline = 0.
        self.stair_hold = True
        if previous is not None:
            self._stop(force=True)
        current = self._fsm()
        if current not in GAIT_IDS:
            self._handoff = self.stair_hold = current == 1000
            return f"현재 FSM={current} · B0 인계는 WalkRun(FSM {B0_ENTRY_FSM})에서 요청"
        if previous is None:
            self._stop(force=True)
        if self.stair_factory is None:
            self.stair_hold = False
            return "속도 0 요청 수락 · B0는 GPU 실기 텔레옵에서만 지원"
        # A successful SwitchToUserCtrl RPC in Walk (501) left the PC2 in
        # 501. Never insert a Run transition on behalf of the operator.
        after_stop = self._fsm()
        if (current != B0_ENTRY_FSM or previous not in (None, B0_ENTRY_FSM)
                or after_stop != B0_ENTRY_FSM or self._awaiting_fsm is not None):
            self.stair_hold = False
            return (f"속도 0 요청 수락 · 현재 FSM={after_stop} · B0 인계 요청 없음"
                    f" · WalkRun(FSM {B0_ENTRY_FSM}) 정지 상태에서 s 선택")
        if self.exit_requested or (cancel_requested and cancel_requested()):
            self.stair_hold = False
            return "B0 선택 취소 · 속도 0 요청 수락"
        if not all(callable(getattr(self.client, name, None))
                   for name in ("SwitchToUserCtrl", "SwitchToInternalCtrlLast")):
            raise RuntimeError("설치된 SDK 바인딩에 사용자 제어 전환 함수 없음")
        self.b0_scale = 1.
        self.stairs = self.stair_factory()
        return f"s · FSM {current} 정지 요청 수락 · B0 정책 선택 · 전진 설정 {self.b0_speed:.2f} m/s · {self.stairs.status}"

    def _sync_stairs(self, current, now):
        job = self.stairs
        if job.phase in ("preparing", "ready"):
            if current != B0_ENTRY_FSM:
                raise RuntimeError(f"준비 중 FSM={current}로 변경")
        elif job.phase == "returning":
            if current == B0_ENTRY_FSM:
                self._handoff = self.stair_hold = False
                self._finish_stairs()
                return f"FSM {current} 복귀 확인 · 내장 보행 · 새 이동 키 대기"
            if current != 1000 or now >= self._switch_timeout:
                raise RuntimeError(f"복귀 미확인 · FSM={current}")
        elif job.phase == "entering" and current != 1000:
            if current != B0_ENTRY_FSM:
                raise RuntimeError(f"인계 대기 중 FSM={current}")
            if now >= self._switch_timeout:
                raise RuntimeError(f"{CONFIRM_SECONDS:g}초 내 FSM 1000 미확인 · 마지막 FSM={current}")
        elif current != 1000:
            job.observed_exit = (current, now)
            raise RuntimeError(f"사용자 제어 이탈 · FSM={current}")
        elif job.phase == "released":
            job.phase = "returning"
            self._check("SwitchToInternalCtrl(LAST)", self.client.SwitchToInternalCtrlLast())
            self._switch_timeout = self.clock() + CONFIRM_SECONDS
            self._next_check = 0.
            return f"내장 보행 복귀 요청 수락 · FSM {B0_ENTRY_FSM} 확인 중"
        elif job.phase != "releasing":
            job.owner(now)
        # The robot can take longer than 100 ms to switch. Do not add a
        # further 100 ms blind interval while waiting for the first lease.
        interval = HANDOFF_POLL_SECONDS if job.phase == "entering" else REPEAT_INTERVAL
        self._next_check = now + interval

    def _stair_tick(self):
        job = self.stairs
        phase = job.phase
        note = job.poll()
        if self._pending == "n" and not job.step_ready:
            self._pending = None
        if phase != "active" and job.phase == "active":
            self._last_stop_at = self.clock()
        if self.clock() >= self._next_check or job.phase == "released":
            current = self._fsm()
            message = self._sync_stairs(current, self.clock())
            if message:
                return message
        return note

    def _stair_key(self, key, cancel_requested, received_at):
        selected, self._pending = self._pending, None
        self._blocked_motion = None
        job = self.stairs
        stop = key in ("k", "K", " ", "\x1b")
        enter = key in ("\r", "\n")
        if key == "f":
            current = self._fsm()
            if job is not None:
                note = self._sync_stairs(current, self.clock())
                if note:
                    return note
            return self._status(current)
        if job is None:
            if not self._handoff and (key == "s" or stop):
                if key == "s":
                    return self._request_stairs(cancel_requested)
                current = self._fsm()
                if current in GAIT_IDS:
                    self._stop(force=True)
                    self.stair_hold = False
                    return "속도 0 요청 수락 · 내장 보행"
            if key in ("b", "8"):
                # No worker remains. This only acknowledges the existing gait.
                current = self._static_gait((501, B0_ENTRY_FSM))
                self._handoff = self.stair_hold = False
                self._last_stop_at = self.clock()
                return f"FSM {current} 확인 · 내장 보행 · 새 이동 키 대기"
            return "B0 미동작 · f 상태 조회 · 내장 보행 정지 상태에서 b로 입력 복귀"
        if job.phase in ("preparing", "ready"):
            if stop or key in ("8", "b"):
                self._finish_stairs()
                self.stair_hold = False
                return "B0 선택 취소 · 제어권 전환 없음"
            if enter and job.phase == "ready":
                self._static_gait((B0_ENTRY_FSM,))
                job.poll()
                if self.exit_requested or (cancel_requested and cancel_requested()):
                    return "인계 취소 · 정지 상태에서 Enter로 다시 요청"
                if not job.request(self.clock()):
                    return "B0 정지 목표 갱신 중 · 인계 요청 없음 · 최신 상태 확인 후 Enter"
                self._handoff = True
                job.phase = "entering"
                self._check("SwitchToUserCtrl", self.client.SwitchToUserCtrl())
                job.accepted_at = self.clock()
                self._switch_timeout = job.accepted_at + CONFIRM_SECONDS
                self._next_check = 0.
                return "B0 인계 요청 수락 · FSM 1000 확인 중"
            return "B0 준비 중 · 준비 완료 후 Enter" if job.phase == "preparing" else "B0 준비 완료 · Enter로 인계"
        if job.phase != "active":
            return "B0 제어권 전환 확인 중 · 이동 요청 없음"
        if key in ("b", "8"):
            job.hold()
            if selected != "b":
                self._confirm_deadline = self.clock() + CONFIRM_SECONDS
            self._pending = "b"
            return "표준 직립·정지 확인 후 4초 안에 Enter로 내장 보행 복귀"
        if selected == "b" and enter:
            if (self.clock() >= self._confirm_deadline or (cancel_requested and cancel_requested())
                    or self.exit_requested):
                return "복귀 취소 · B0 유지"
            job.release()
            return "B0 정지 상태 확인 중"
        if key == "n":
            if job.deadline and not job.step_busy:
                job.hold()
                self._last_stop_at = self.clock()
                return "연속 전진 중단 · 정지 확인 후 새 n → Enter · 예약 없음"
            if not job.step_ready or job.deadline:
                return "한 단 입력 대기 불가 · 정지 조건 미충족 · 예약 없음"
            if selected != "n":
                self._confirm_deadline = self.clock() + CONFIRM_SECONDS
            self._pending = "n"
            return "양발 지지와 정지 확인 후 4초 안에 Enter로 한 단 요청"
        if enter and selected != "n" and (not job.deadline or job.step_busy):
            return "한 단 예약 없음 · 정지 확인 후 새 n → Enter"
        single = enter and selected == "n"
        if single or (self.rise_cm is None and key == "i" and selected is None):
            if single and (not job.step_ready or self.clock() >= self._confirm_deadline):
                return "한 단 확인 만료 · 정지 확인 후 새 n → Enter"
            received = self.clock() if received_at is None else received_at
            if self._last_stop_at is not None and received < self._last_stop_at:
                return "전진 입력 만료 · 인계 또는 정지 후 새 키 대기"
            if self.exit_requested or (cancel_requested and cancel_requested()):
                job.hold()
                return "전진 취소"
            first = not job.deadline
            if self.clock() >= self._next_check:
                self._sync_stairs(self._fsm(), self.clock())
                if self.exit_requested or (cancel_requested and cancel_requested()):
                    job.hold()
                    return "전진 취소"
            if not 0 <= self.clock()-received < PULSE_SECONDS:
                job.hold()
                return "전진 입력 만료"
            rejected = job.forward(received, self.b0_speed, single=single)
            if rejected:
                return rejected
            if single:
                return f"한 단 요청 · {self.b0_speed:.3f} m/s · 자동 연장 없음"
            return f"B0 전진 입력 {self.b0_speed:.3f} m/s" if first else None
        if key in SPEED_FACTORS or key in ("+", "-", "="):
            if self.straight_speed is None:
                scale = (self.b0_scale * SPEED_FACTORS[key][0] if key in SPEED_FACTORS else
                         self.b0_scale + (-.25 if key == "-" else .25))
                self.b0_scale = min(1., max(.5, scale))
            return self.speed_summary() + " · 다음 이동 입력부터 적용합니다."
        job.hold()
        self._last_stop_at = self.clock()
        if stop:
            return "B0 속도 0 요청 · 실제 정지 미확인"
        if self.rise_cm is not None:
            return "한 단 모드 · 속도 0 요청 · 정지 확인 후 n → Enter"
        return "B0는 전진만 지원 · 속도 0 요청 · b 또는 8 → Enter로 내장 보행 복귀"

    def handle(self, key, *, received_at=None, cancel_requested=None):
        """Dispatch a single operator event. Never renew a command from an expired input."""
        try:
            if not self.mujoco and (self.stair_hold or key == "s"):
                return self._stair_key(key, cancel_requested, received_at)
            if key not in VELOCITY:
                self._blocked_motion = None
            if key in ("\r", "\n"):
                selected, self._pending = self._pending, None
                if selected is None:
                    return None
                if self.clock() >= self._confirm_deadline:
                    return "모드 선택 시간이 지났습니다."
                return self._confirm(selected, cancel_requested)

            if self._pending is not None and self._pending == key:
                return None  # Key repeat neither confirms nor extends the deadline.
            previous, self._pending = self._pending, None
            if key in (" ", "k", "K"):
                return "속도 0 요청 수락." + self._stop(force=True)
            if key == "f":
                current = self._fsm()
                return self._status(current)
            if self.mujoco and ((key in MODES and key not in self.modes) or key in SPEED_LIMITS):
                self._stop()
                if key in MODES:
                    kind, value, label = MODES[key]
                    mode = f"{label.partition(' · ')[0]} ({'FSM' if kind == 'fsm' else '균형 설정'} {value})"
                else:
                    mode = "달리기 속도 상한"
                return f"이 시뮬레이터는 {key} 키의 {mode} 기능을 지원하지 않습니다. {MUJOCO_WALK_HINT}"
            if previous is not None and key not in self.modes:
                return "모드 선택을 취소했습니다."
            if key in SPEED_FACTORS or key in ("+", "-", "="):
                return self._adjust_speed(key)
            if key in SPEED_LIMITS:
                current = self._fsm()
                blocked = self._check_mode(current, RUN_IDS, "달리기 속도 상한은 Run(801/802)에서 설정하세요.")
                if blocked:
                    return blocked
                mode, limit = SPEED_LIMITS[key]
                self._check("SetSpeedMode", self.client.SetSpeedMode(mode))
                return f"SetSpeedMode({mode}) 수락 · 달리기 속도 상한 {limit:.1f} m/s."
            if key not in VELOCITY and key not in self.modes:
                if self._moving_key:
                    self._stop()
                    return "이동 중단 · 속도 0 요청 수락."
                return None
            if key in self.modes:
                self._stop()
                self._pending = key
                self._confirm_deadline = self.clock() + CONFIRM_SECONDS
                return f"{self.modes[key][2]} · 4초 이내 Enter로 요청, Esc로 취소."
            return self._move(key, self.clock() if received_at is None else received_at, cancel_requested)
        except Exception as error:
            if self.stairs is not None:
                return self._abort_stairs(error)
            return self._fault(error)

    def tick(self, input_waiting=lambda: False):
        """Monitor the active gait; timed velocities also refresh until input expires."""
        now = self.clock()
        if self.stairs is not None:
            try:
                note = self._stair_tick()
                if note:
                    return note
            except Exception as exc:
                return self._abort_stairs(exc)
        if self._pending is not None and now >= self._confirm_deadline:
            expired, self._pending = self._pending, None
            if expired == "n" and self.stair_hold:
                return "한 단 확인 만료 · 정지 확인 후 새 n → Enter"
            if self.stair_hold:
                return "복귀 확인 시간 만료 · b → Enter로 다시 요청"
            return "모드 선택 시간이 지났습니다."
        if self.exit_requested or not self._moving_key:
            return None
        try:
            if now >= self._motion_deadline:
                return "키 반복 입력 만료 · 속도 0 요청 수락." + self._stop()
            if now - self._last_motion_check >= REPEAT_INTERVAL and not input_waiting():
                return self._update_motion(self._moving_key, self._motion_deadline,
                                           cancel_requested=input_waiting) or ""
        except Exception as error:
            return self._fault(error)
        return None

    def close(self, *, force_stop=False):
        if self.stairs is not None:
            self._finish_stairs()
        if self._handoff:
            return "B0 송신 종료 · 내장 제어 복귀·정지 미확인 · 물리 조종기 확인"
        return self._close_motion(force_stop)

    def _close_motion(self, force_stop):
        self._pending = self._awaiting_fsm = None
        if not (force_stop or self._moving_key):
            return "텔레옵을 종료했습니다."

        # A lost reply leaves the result uncertain. Retry only the idempotent
        # zero command, with the SDK's existing finite timeout on both attempts.
        for attempt in range(2):
            try:
                summary = self._stop(force=True)
                return "종료 정지 · 속도 0 요청 수락. 텔레옵을 종료했습니다." + summary
            except Exception as error:
                if attempt == 1:
                    check = "MuJoCo 창에서 정지를 확인하세요." if self.mujoco else "물리 조종기로 정지를 확인하세요."
                    raise RuntimeError(
                        f"종료 정지 미확인 · 속도 0 수락을 2회 모두 확인하지 못했습니다 ({error}). {check}"
                    ) from error
