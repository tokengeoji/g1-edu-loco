# Author: Codex (IIC)
"""One local, non-publishing B0 process per confirmed 501 stop. No DDS imports."""
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


class StairSession:
    def __init__(self, interface, domain):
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
                    [sys.executable, "-B", str(worker), str(child.fileno()), interface, str(domain)],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, env=env,
                    pass_fds=(child.fileno(),), start_new_session=True)
        except BaseException:
            self.sock.close()
            raise
        self.ready = self.armed = False
        self.deadline = 0.
        self.status = "CUDA 초기화 · D435i 및 FSM 501 정적 상태 확인 중"
        self.timeout = time.monotonic() + 35.
        self.closing = None

    def forward(self, received_at):
        now = time.monotonic()
        if not self.armed or self.closing is not None:
            return
        if not 0 <= now-received_at < 1. or (self.deadline and now >= self.deadline):
            raise RuntimeError("전진 입력 만료")
        self.deadline = received_at + 1.
        self.sock.send(f"i {self.deadline}".encode("ascii"))

    def stop(self):
        # Closing this endpoint cancels the worker even on terminal loss.
        if self.closing is None:
            self.closing = time.monotonic()
            self.ready = self.armed = False
            self.deadline = 0.
            self.sock.close()
            self.status = "종료 중"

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
        """Return (finished, new operator message). Never wait on camera or GPU."""
        now = time.monotonic()
        if self.closing is not None:
            if now-self.closing > 2.:
                self._kill()
            return self.process.poll() is not None, None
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
            if state == "ready" and not self.ready:
                self.ready = True
                self.status = "정지 목표 계산 중"
                note = "B0 정지 목표 검사 통과 · Enter 후 새 i/↑로 가상 전진 · 기체 제어는 내장 501"
            elif state.startswith("status "):
                self.status = state[7:]
            else:
                raise RuntimeError("B0 응답 오류")
            self.timeout = now + 3.
        if self.process.poll() is not None or now >= self.timeout:
            raise RuntimeError("B0 응답 중단")
        if self.deadline and now >= self.deadline:
            raise RuntimeError("전진 입력 1초 만료")
        return False, note
