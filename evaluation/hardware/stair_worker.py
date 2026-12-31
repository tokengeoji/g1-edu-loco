# Author: Codex (IIC)
"""Isolated CUDA and SDK2 worker for a supported G1 UserCtrl trial."""
import select
import socket
import sys
import time

import numpy as np

if __package__:
    from .b0_predict import cuda_predictor
    from .handoff_trace import HandoffTrace
else:
    from b0_predict import cuda_predictor
    from handoff_trace import HandoffTrace

from g1_teleop.single_step import SingleStep
from g1_teleop.control import B0_ENTRY_FSM, B0_FORWARD_SPEED, PULSE_SECONDS


class UserOutput:
    """SDK2 G1 expert interface, never the service-disabling rt/lowcmd path."""

    def __init__(self, native):
        self.sdk = native
        self.output = native.allocate()
        native.open_output(self.output)

    def check_reader(self):
        if not self.sdk.matched(self.output):
            raise RuntimeError("rt/user_lowcmd 구독자 미확인")

    def prepare(self, frame, state):
        payload = np.asarray(frame, dtype=np.float32).tobytes()
        self.sdk.prepare(self.output, state.mode_pr, state.mode_machine, payload)

    def write(self):
        if not self.sdk.write(self.output):
            raise RuntimeError("rt/user_lowcmd 구독자 또는 전송 미확인")

    def close(self):
        self.output = None


class Link:
    def __init__(self, sock, clock=time.monotonic, rise_cm=None, integrated=False):
        self.integrated = integrated
        self.step = SingleStep(rise_cm) if integrated or rise_cm is not None else None
        self.sock, self.clock = sock, clock
        self.sock.setblocking(False)
        self.enabled = self.owned = self.started = False
        self.releasing = self.closing = False
        self.released = False
        self.blocked = False
        self.deadline = self.owner_until = 0.
        self.speed = B0_FORWARD_SPEED
        self.writes = 0
        self.trace = HandoffTrace()
        self.zero_required = self.sent_forward = self.failed = False

    def fail(self, reason):
        if not self.failed:
            self.failed = True
            try:
                self.send(("error " + reason[:400] + " · " + self.trace.summary()).rstrip(" ·"))
            except OSError:
                pass

    def send(self, message):
        self.sock.send(message.encode("utf8"))

    def wait(self, seconds, predictor):
        # During entry wake on the first lease. A stop that invalidated the
        # last walking goal can resume as soon as its new result arrives.
        if not self.owned:
            channel = self.sock
        elif self.zero_required and predictor.pending:
            channel = predictor.channel
        else:
            return time.sleep(seconds)
        return bool(select.select([channel], [], [], seconds)[0])

    def ready(self):
        self.send("ready")
        self.enabled = True

    def progress(self, phase, decisions, peak_pd):
        timing = self.trace.summary() or f"송신 {self.writes}회"
        self.send(f"status {phase} · B0 {decisions}회 · PD 요구 최대 {peak_pd:.3f}배 · {timing}")

    def step_status(self):
        self.send(f"step {self.step.phase} {self.step.note}")

    def stop_step(self, reason):
        if self.step is not None and self.step.phase in ("climb", "settle"):
            self.step.cancel(reason)
            self.step_status()

    def observe_step(self, stamp, sample, stationary):
        step = self.step
        phase = step.phase
        if self.deadline and phase != "climb":
            return True  # Continuous i uses the original policy and expiry.
        step.observe(stamp, sample[0], sample[3], stationary)
        if step.phase != phase:
            self.step_status()
        if step.phase != "climb":
            self.deadline = 0.
            self.zero_required |= self.sent_forward
        return step.phase == "climb"

    def reject_forward(self, reason):
        self.blocked = self.step is None or self.step.phase != "climb"
        self.stop_step(reason)
        self.deadline = 0.
        self.send(f"status blocked 첫 전진 거부 · {reason} · B0 속도 0 유지 · 키 반복 입력 취소")

    def command(self):
        if self.released:
            return "stop"
        now = self.clock()
        if self.owned and now >= self.owner_until:
            raise RuntimeError("FSM 1000 확인 만료")
        if now >= self.deadline:
            if self.deadline:
                self.stop_step("입력 만료")
            self.deadline = 0.
            self.zero_required |= self.sent_forward
        stopped = False
        while not self.closing:
            try:
                packet = self.sock.recv(128)
            except BlockingIOError:
                break
            except ConnectionResetError:
                packet = b""
            if not packet:
                self.closing = True
                self.deadline = 0.
                break
            fields = packet.split()
            if packet == b"revoke" or (len(fields) == 3 and fields[0] == b"revoke"):
                if len(fields) == 3 and self.trace.times is not None:
                    self.trace.times.update(exit_fsm=int(fields[1]), exit_observed_ns=round(float(fields[2])*1e9))
                self.owned = False
                self.closing = True
                self.deadline = 0.
            elif packet == b"k":
                self.stop_step("수동 정지")
                self.deadline = 0.
                self.blocked = False
                stopped = True
                self.zero_required |= self.sent_forward
            elif self.enabled and not self.owned and len(fields) == 2 and fields[0] == b"switch":
                # Timestamp only. This message never authorizes a motor write.
                self.trace.request(float(fields[1]))
            elif self.enabled and len(fields) in (2, 4) and fields[0] == b"owner":
                until = float(fields[1])
                if not now < until <= self.clock()+PULSE_SECONDS or until < self.owner_until:
                    raise RuntimeError("제어권 확인 만료 또는 역순")
                if len(fields) == 4:
                    requested, accepted = map(float, fields[2:])
                    if self.owned or not 0 < requested <= accepted <= until:
                        raise RuntimeError("제어권 인계 시각 오류")
                    self.trace.ownership(requested, accepted, until-PULSE_SECONDS)
                if self.trace.times is not None:
                    self.trace.times["last_owner_ns"] = round((until-PULSE_SECONDS)*1e9)
                self.owner_until, self.owned = until, True
            elif self.started and not self.releasing and len(fields) == 3 and fields[0] in (b"i", b"step"):
                if stopped or self.blocked:
                    continue
                single = fields[0] == b"step"
                if single:
                    if self.step is None:
                        raise RuntimeError("한 단 모드 미선택")
                    if self.deadline or self.zero_required or not self.step.start():
                        self.step_status()
                        continue
                elif self.step is not None:
                    if not self.integrated or self.step.phase in ("climb", "settle"):
                        self.step_status()
                        continue
                    if not self.deadline:
                        self.step.continuous()
                until, speed = map(float, fields[1:])
                if not (now < until <= self.clock()+PULSE_SECONDS and until >= self.deadline
                        and 0 < speed <= B0_FORWARD_SPEED):
                    raise RuntimeError("전진 입력 기한 또는 속도 오류")
                self.deadline, self.speed = until, speed
                if single:
                    self.step_status()
            elif self.started and packet == b"return":
                self.deadline = 0.
                self.releasing = True
            else:
                raise RuntimeError("준비 전 또는 잘못된 입력")
        if self.closing and not self.owned:
            return "stop"
        return "forward" if self.deadline and not self.zero_required else "hold"

    def stage(self, frame, state, command, controller, check_time):
        if not self.owned:
            return False
        self.output.prepare(frame, state)
        # Check cancellation after GPU inference, HG packing and CRC, too.
        if self.command() != command:
            return False
        check_time()
        if self.releasing and not self.closing:
            self.releasing = False
            if controller.can_return:
                self.owned = self.started = self.enabled = False
                self.released = True
                self.send("released")
                return False
            self.send("unstable")
        self.output.write()
        self.writes += 1
        if self.trace.current is not None:
            self.trace.written(round(self.clock()*1.e9), frame, self.trace.source)
        self.sent_forward = command == "forward"
        if not self.sent_forward:
            self.zero_required = False
        if self.closing:
            self.owned = False
        elif not self.started:
            self.started = True
            # Acknowledgement follows a successful DDS write, never an RPC alone.
            self.send(("active " + self.trace.summary()).rstrip())
        return True


def run(link, interface, domain):
    import pc2_stairs as pc

    policy = pc.JointLayout(pc.bundle(pc.BUNDLE))
    pc.check_mapping(policy)
    if link.command() == "stop":
        return
    pc.static_snapshot(interface, domain, allowed_fsms=(B0_ENTRY_FSM,))
    if link.command() == "stop":
        return
    import _g1_userctrl as transport

    with cuda_predictor() as predictor:
        if link.command() == "stop":
            return
        pc.realsense._sdk()
        handle = transport.subscribe(domain, interface)
        # The camera thread only gathers calibrated Z16 crops. The separate
        # CUDA process normalizes the crop, runs the networks and owns history.
        with pc.depth_stream(lambda batch, scale: batch, continuous=True) as depth:
            link.output = UserOutput(transport)
            try:
                if link.trace is not None:
                    link.trace.policy = pc.MODEL
                pc.run_stairs(policy, None, None, depth, None, link, predictor=predictor,
                              wait=lambda dt: link.wait(dt, predictor),
                              read_motor=lambda: transport.snapshot(handle), trace=link.trace)
            except Exception as exc:
                link.fail(str(exc))  # Notify the terminal before camera/CUDA teardown.
                raise
            finally:
                link.output.close()


def main(args):
    # Refuse older terminals that do not send the handoff timing protocol.
    if len(args) == 3 or (len(args) == 4 and args[0] == "--b0-policy"):
        with socket.socket(fileno=int(args[-3])) as channel:
            channel.send("error 구버전 텔레옵 · 분리 송신 미지원 · 인계 없음".encode())
        return 1
    rise_cm = None
    if len(args) == 6 and args[4] == "--single-step":
        rise_cm = float(args[5])
        args = args[:4]
    if len(args) != 4 or args[0] not in ("--b0-split", "--b0-steps"):
        return 2
    with socket.socket(fileno=int(args[1])) as channel:
        link = Link(channel, rise_cm=rise_cm, integrated=args[0] == "--b0-steps" and rise_cm is None)
        reason = "closed"
        try:
            run(link, args[2], int(args[3]))
            if link.released:
                reason = "released"
        except Exception as exc:
            reason = str(exc)[:400]
            link.fail(reason)
            return 1
        finally:
            try:
                link.trace.save(reason)
            except (OSError, ValueError) as exc:
                print(f"B0 인계 기록 실패 · {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
