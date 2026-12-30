# Author: Codex (IIC)
"""One isolated B0 motor worker per operator request."""
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from .control import PULSE_SECONDS


class StairSession:
    def __init__(self, interface, domain, rise_cm=None):
        self.observed_exit = None
        self.step_busy = False
        self.step_ready = False
        self.step_status = "n → Enter 한 단 · 정지 확인 중" if rise_cm is None else f"한 단 {rise_cm:g} cm · 정지 확인 중"
        self.continuous = rise_cm is None
        options = [] if rise_cm is None else ["--single-step", str(rise_cm)]
        root = Path(__file__).resolve().parents[2]
        worker = root / "evaluation/hardware/stair_worker.py"
        if not worker.is_file():
            raise RuntimeError("B0 실행 파일 없음")
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env["PYTHONPATH"] = os.pathsep.join((str(root/"wheels"), "/opt/unitree_sdk2_python",
                                             str(root/"src"), env.get("PYTHONPATH", "")))
        self.sock, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.sock.setblocking(False)
        try:
            with child:
                self.process = subprocess.Popen(
                    [sys.executable, "-B", str(worker), "--b0-steps", str(child.fileno()), interface, str(domain), *options],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, env=env,
                    pass_fds=(child.fileno(),), start_new_session=True)
        except BaseException:
            self.sock.close()
            raise
        self.phase = "preparing"
        self.preview_until = 0.
        self.blocked = None
        self.repeat_until = 0.
        self.deadline = 0.
        self.status = "CUDA · D435i · 관절 · 몸통 IMU 확인 중"
        self.timeout = time.monotonic() + 35.
        self.closing = None

    def request(self, now):
        if now >= self.preview_until:
            return False
        self.requested_at = now
        self.sock.send(f"switch {now}".encode("ascii"))
        return True

    def owner(self, now):
        if self.phase not in ("entering", "starting", "active"):
            raise RuntimeError("B0 제어권 확인 순서 오류")
        message = f"owner {now+PULSE_SECONDS}"
        if self.phase == "entering":
            message += f" {self.requested_at} {self.accepted_at}"
        self.sock.send(message.encode("ascii"))
        if self.phase == "entering":
            self.phase = "starting"

    def forward(self, received_at, speed, *, single=False):
        now = time.monotonic()
        if self.phase != "active" or not 0 <= now-received_at < PULSE_SECONDS:
            raise RuntimeError("전진 입력 만료 또는 인계 미확인")
        if self.step_busy:
            # Held i during a step must not become continuous motion at landing.
            self.repeat_until = received_at + PULSE_SECONDS
            self.blocked = "한 단 진행 중 · 연속 전진 예약 없음 · i를 놓고 정지 후 다시 입력"
            return self.blocked
        if not single and self.blocked and received_at < self.repeat_until:
            self.repeat_until = max(self.repeat_until, received_at + PULSE_SECONDS)
            return self.blocked
        self.blocked = None
        if self.deadline and received_at + PULSE_SECONDS <= self.deadline:
            return
        self.deadline = received_at + PULSE_SECONDS
        self.step_busy = single
        self.step_ready = False
        key = "step" if single else "i"
        self.step_status = "한 단 요청 중" if single else "연속 전진 · 한 단 요청은 정지 후 가능"
        self.sock.send(f"{key} {self.deadline} {speed}".encode("ascii"))

    def hold(self):
        self.deadline = 0.
        self.blocked = None
        self.step_busy = False
        if not self.step_ready:
            self.step_status = "속도 0 요청 · 정지 확인 중"
        self.sock.send(b"k")

    def release(self):
        self.deadline = 0.
        self.sock.send(b"return")
        self.phase = "releasing"

    def revoke(self):
        try:
            if self.observed_exit is None:
                self.sock.send(b"revoke")
            else:
                fsm, now = self.observed_exit
                self.sock.send(f"revoke {fsm} {now}".encode("ascii"))
        except OSError:
            pass

    def stop(self):
        if self.closing is None:
            self.closing = time.monotonic()
            self.deadline = 0.
            self.sock.close()

    def _kill(self):
        # The worker owns a new session, including any in-flight CUDA compiler.
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def close(self):
        self.stop()
        try:
            self.process.wait(timeout=2.)
        except subprocess.TimeoutExpired:
            self._kill()
            self.process.wait(timeout=2.)

    def poll(self):
        """Consume worker acknowledgements without waiting on the camera or GPU."""
        if self.phase == "returning":
            return None  # The release acknowledgement was the last worker event.
        now = time.monotonic()
        note = None
        while True:
            try:
                packet = self.sock.recv(2048)
            except BlockingIOError:
                break
            if not packet:
                raise RuntimeError("B0 연결 종료")
            state = packet.decode("utf8")
            if state.startswith("error "):
                raise RuntimeError(state[6:])
            if state.startswith("preview "):
                self.preview_until = int(state[8:])/1e9
            elif state == "ready" and self.phase == "preparing":
                self.phase = "ready"
                note = ("B0 준비 완료 · 속도 0 목표 검사 통과 · 모터 송신 없음 · 거치대 지지, 표준 직립, 온도·배터리와 물리 조종기 확인 후 "
                        "Enter로 실제 모터 제어권 인계 · Esc 취소")
            elif (state == "active" or state.startswith("active ")) and self.phase == "starting":
                self.phase = "active"
                movement = ("i/↑ 연속 전진 · " if self.continuous else "") + self.step_status
                note = (f"B0 모터 목표 송신 시작 · FSM=1000 · 속도 0 요청 중에도 발이 움직일 수 있음"
                        f" · {movement} · k/Space 속도 0 요청")
                if state.startswith("active "):
                    self.status = state[7:]
                    note += " · " + self.status
            elif state == "released" and self.phase == "releasing":
                self.phase = "released"
                return None
            elif state == "unstable" and self.phase == "releasing":
                self.phase = "active"
                note = "기체 정지 미확인 · B0 유지 · 복귀하려면 표준 직립에서 b → Enter"
            elif state.startswith("step "):
                if self.deadline and not self.step_busy:
                    # A readiness notice in flight cannot cancel continuous i.
                    continue
                _, phase, self.step_status = state.split(" ", 2)
                self.step_ready = phase == "ready"
                self.step_busy = phase in ("climb", "settle")
                if phase != "climb":
                    self.deadline = 0.
                if self.phase == "active":
                    note = self.step_status
            elif state.startswith("status blocked "):
                if self.phase == "active" and self.deadline:
                    # Cancel even a newer i queued after k while the rejection
                    # was in flight. Ignore repeats until key expiry or stop.
                    self.hold()
                    self.blocked = note = state[len("status blocked "):]
                    self.repeat_until = now + PULSE_SECONDS
            elif state.startswith("status "):
                self.status = state[7:]
            else:
                raise RuntimeError("B0 응답 오류")
            self.timeout = now + 3.
        if self.process.poll() is not None or now >= self.timeout:
            raise RuntimeError("B0 응답 중단")
        if self.deadline and now >= self.deadline:
            self.hold()
            note = "전진 입력 만료 · B0 속도 0 요청 · 실제 정지 미확인"
        return note
