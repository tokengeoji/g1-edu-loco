# Author: Codex (IIC)
"""Keyboard gate for the frozen B0 MuJoCo trial. No SDK or robot command path."""
from collections import Counter
import hashlib
import os
from pathlib import Path
import select
import sys
import time

MODEL = "gpu1_physxfit_200"
HASHES = {
    MODEL + "/exported/actor.onnx": "8b38401aa8471e3d0a3f0e74eaa8296fad228e7aeafea6ebf080d810ad5c4b81",
    MODEL + "/exported/0-depth_encoder.onnx": "5d3be0cefc8e81e56857f68f6c9efcc697ac7d241f71c9bc10855eef9e39396d",
    MODEL + "/feedback.onnx": "0a62c1a38a32abe7eefb167cd937abcc41a1a012cfd8b3e85b826b8872c35241",
    MODEL + "/residual.json": "e110d8f037a44f4f7c42ba3335a63f955596c9cfd771289eeb775c523dc87b7e",
    MODEL + "/feedback.json": "1169dc7202fdc03049085aa4b99e9fe37cf697e9e4f5dab011cae055ac105d27",
    MODEL + "/params/env.yaml": "a024428440bbb4d5324e18fb0b24fbcca743e08210f960657d8f82055103c69e",
    MODEL + "/export.json": "a6efd2d8897d3049a3e69663f6260463c7ff275057e83dd45de10eb9fdcc09f3",
    "after1/hardware.json": "32ab42b877dd95c7b0aa50fdd585131086060ab9aefd7a5b4624119c6e52ef12",
    "source/matrix_50.json": "3c186dee42c1edf730fc998c4fc8c5ad2207139edc79421662751a7f11f8e3e1",
    "source/eng5_depth_hz_runner.py": "ac2211ed3dde0e9aa7a5f70e45a857ebccb824a77c15f7347efeb46571b56831",
    "source/eng5_judge.py": "66daf229aefbf31907ade80e72b7dd75805928cc70a1f62f8fcf7d35e57fec5b",
    "source/eng5_scene.py": "1745fb8b82423a498573f05fd2eab41abe74bc45b4b46845939d3055a5726945",
    "/opt/unitree_mujoco/unitree_robots/g1/g1_29dof.xml":
        "423e28bd718b19f7a65cda539b6f794ddbb268b4b9bdbd85f4bd982b30729617",
}


def check_assets(root):
    for name, digest in HASHES.items():
        path = root / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"B0 구성 불일치 · {name}")


class Stopped(Exception):
    """Operator stop ends this simulation, including on key expiry."""


class Keyboard:
    def __init__(self, fd, keys):
        self.fd = fd
        self.keys = keys
        self.exiting = False
        self.deadline = None
        self.next_tick = None
        self.last_level = None

    def stop(self, *_):
        self.exiting = True

    def accept(self, key, now):
        if self.exiting or (self.deadline is not None and now >= self.deadline):
            raise Stopped("입력 만료 또는 종료 요청")
        if key == "i":
            self.deadline = now + 1.
        elif key is not None:
            raise Stopped("키 입력으로 종료")

    def wait(self, tick, level):
        if self.exiting:
            raise Stopped("종료 요청")
        if tick < 50:  # One second simulated standing with a zero command.
            return
        if self.last_level != level:
            print(f"[MuJoCo B0] 시뮬레이션 {tick/50:.2f}초 · 지지 진행 {level}/10 · 최종 검산 전",
                  flush=True)
            self.last_level = level
        if self.deadline is None:
            # Discard forward repeats from initialization, but honor queued stops.
            while select.select([self.fd], [], [], 0)[0]:
                if self.exiting or self.keys.read_from(self.fd, "i") != "i":
                    raise Stopped("준비 중 종료 요청")
            print("[MuJoCo B0] 준비 · i 또는 ↑를 누르고 전진 · k / Space / Ctrl+C 종료 · 입력 만료 1초",
                  flush=True)
        while True:
            now = time.monotonic()
            self.accept(None, now)
            delay = .05 if self.next_tick is None else max(0., self.next_tick - now)
            if self.deadline is not None:
                delay = min(delay, self.deadline - now)
            if select.select([self.fd], [], [], delay)[0]:
                key = self.keys.read_from(self.fd, "i" if self.deadline else None, self.deadline)
                self.accept(key, time.monotonic())
            now = time.monotonic()
            self.accept(None, now)
            if self.deadline and (self.next_tick is None or now >= self.next_tick):
                self.next_tick = now + .02
                return


class StopKeyboard(Keyboard):
    """The hold remains in charge until confirmation and a new forward key."""

    def __init__(self, fd, keys, entry):
        super().__init__(fd, keys)
        self.keys.commands += b"s"
        self.entry = entry
        self.entry.keys = self
        self.brake = self.armed = self.go = self.prompted = False

    def accept(self, key, now):
        super().accept(None, now)
        if key is None:
            return
        if self.go:
            return super().accept(key, now)
        if key == "s":
            self.armed = self.prompted = False
            if not self.brake:
                print("[MuJoCo] 정지 요청 · 양발 지지와 속도 확인 중", flush=True)
            self.brake = True
            self.deadline = None
            return
        if self.brake and key in ("\r", "\n"):
            if self.entry.ready and not self.armed:
                self.armed = True
                print("[MuJoCo] 계단 모드 선택 · 새 i 또는 ↑ 입력으로 출발", flush=True)
            return
        if key == "i" and self.brake:
            if not self.armed or not self.entry.ready:
                return
            self.go = True
        super().accept(key, now)

    def wait(self, tick, level):
        if self.go:
            return super().wait(tick, level)
        if self.exiting:
            raise Stopped("종료 요청")
        if tick < 50:
            return
        if tick == 50:
            while select.select([self.fd], [], [], 0)[0]:
                if self.exiting or self.keys.read_from(self.fd, "i") != "i":
                    raise Stopped("준비 중 종료 요청")
            print("[MuJoCo] i 또는 ↑로 평지 전진 · 약 62 cm에서 s로 제동 · k / Space / Ctrl+C 종료",
                  flush=True)
        cm = (1.-self.entry.r.data.qpos[0])*100
        if self.brake:
            if not self.entry.ready:
                self.armed = self.prompted = False
            elif not self.prompted:
                self.prompted = True
                print(f"[MuJoCo] 정지 확인 · 계단 {cm:.1f} cm 앞 · Enter로 계단 모드 선택", flush=True)
        elif tick % 5 == 0:
            print(f"[MuJoCo] 골반에서 첫 단까지 {cm:.1f} cm", flush=True)
        while True:
            now = time.monotonic()
            self.accept(None, now)
            delay = .05 if self.next_tick is None else max(0., self.next_tick-now)
            if self.deadline is not None:
                delay = min(delay, self.deadline-now)
            if select.select([self.fd], [], [], delay)[0]:
                key = self.keys.read_from(self.fd, "i", self.deadline)
                self.accept(key, time.monotonic())
            now = time.monotonic()
            self.accept(None, now)
            if (self.brake or self.deadline) and (self.next_tick is None or now >= self.next_tick):
                self.next_tick = now+.02
                return


def run(direction, index, keys, terminal):
    if (os.environ.get("G1_TELEOP_TARGET") != "mujoco" or not __debug__
            or direction not in ("up", "down") or not 1 <= index <= 100):
        raise RuntimeError("검증 가능한 로컬 MuJoCo 전용 모드입니다.")
    root = Path(__file__).resolve().parent
    check_assets(root)
    os.chdir(root)  # Private staging directory owned by this one CLI process.
    import numpy as np
    import raw_eval
    from strict import episode
    from support_geometry import validate
    from verify_ticks import check_episode

    raw_eval.mode = MODEL
    output = root / "output" / MODEL
    output.mkdir(parents=True)
    stopped_entry = os.environ.get("G1_SIM_ENTRY", "") == "--stopped"
    if stopped_entry:
        from entry_trials import Settled
        from stop_balance import APPROACH, verify_rest
        operator = StopKeyboard(sys.stdin.fileno(), keys, Settled())
    else:
        operator = Keyboard(sys.stdin.fileno(), keys)
    name = "상행" if direction == "up" else "하행"
    print(f"[MuJoCo 전용 · 실기 연결 없음] U346 + F200 · {name} #{index} · 10단 · 0.50 m/s",
          flush=True)
    try:
        with terminal(operator.fd, operator.stop):
            row = raw_eval.trial((MODEL, direction.upper(), index, .50, .18, .29, 10, 1),
                                 operator=operator)
    except Stopped as exc:
        print(f"[MuJoCo B0] {exc} · 완주 판정 없음")
        return 0
    if operator.exiting:
        return 130
    path = output / (row["id"] + ".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row.pop("sha256"):
        raise RuntimeError("시행 파일 손상")
    with np.load(path, allow_pickle=False) as z:
        if stopped_entry:
            e = operator.entry
            if e.switch is None:
                raise RuntimeError("정지 전환 미완료")
            check_episode(dict(z), row, Counter(), approach=(e.stop,e.switch,e.start),
                          approach_speed=APPROACH, landing_distance=e.landing_distance)
            verify_rest(z, e.switch, e.stop, e.dwell, row)
        else:
            check_episode(dict(z), row, Counter())
        stats = episode(z, row)
        geo = validate(z) if stats["safe"] else None
    safe = bool(geo and geo["geometry"] and geo["landing"] and not geo["contact"])
    outcome = "완주" if row["outcome"] == "complete" else f"미완주 ({row['outcome']})"
    print(f"[MuJoCo B0] {row['steps']}틱 · 일반 {outcome} · "
          f"안전 검산 {'통과' if safe else '미통과'} · 시뮬레이션 전용")
    return 0 if safe else 1
