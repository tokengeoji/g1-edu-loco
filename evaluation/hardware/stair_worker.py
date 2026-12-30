# Author: Codex (IIC)
"""Isolated CUDA and SDK2 worker for a supported G1 UserCtrl trial."""
import socket
import sys
import time

from g1_teleop.control import B0_ENTRY_FSM, MAX_STRAIGHT_SPEED, PULSE_SECONDS


class UserOutput:
    """SDK2 G1 expert interface, never the service-disabling rt/lowcmd path."""

    def __init__(self):
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as Message
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC

        self.msg, self.crc = Message(), CRC()
        if len(self.msg.motor_cmd) != 35 or any(m.mode for m in self.msg.motor_cmd):
            raise RuntimeError("G1 HG 메시지 초기화 실패")
        # UserCtrl consumes q/dq/kp/kd/tau as in g1_userctrl_dds_example.
        # Do not enable raw motor modes or populate the six unused slots.
        self.publisher = ChannelPublisher("rt/user_lowcmd", LowCmd_)
        self.publisher.Init()

    def prepare(self, frame, state):
        self.msg.mode_pr = state.mode_pr
        self.msg.mode_machine = state.mode_machine
        for j in range(29):
            motor = self.msg.motor_cmd[j]
            motor.q = float(frame.q[j])
            motor.dq = float(frame.dq[j])
            motor.kp = float(frame.kp[j])
            motor.kd = float(frame.kd[j])
            motor.tau = float(frame.tau[j])
        self.msg.crc = self.crc.Crc(self.msg)

    def write(self):
        # A positive timeout requires a matched reader in the pinned SDK.
        # Less than its 100 ms retry interval prevents retrying a stale frame.
        if not self.publisher.Write(self.msg, timeout=.001):
            raise RuntimeError("rt/user_lowcmd 구독자 또는 전송 미확인")

    def close(self):
        self.publisher.Close()


class Link:
    def __init__(self, sock, clock=time.monotonic):
        self.sock, self.clock = sock, clock
        self.sock.setblocking(False)
        self.enabled = self.owned = self.started = False
        self.releasing = self.closing = False
        self.released = False
        self.blocked = False
        self.deadline = self.owner_until = 0.
        self.speed = MAX_STRAIGHT_SPEED
        self.writes = 0

    def send(self, message):
        self.sock.send(message.encode("utf8"))

    def ready(self):
        self.send("ready")
        self.enabled = True

    def progress(self, phase, decisions, peak_pd):
        self.send(f"status {phase} · B0 {decisions}회 · PD 요구 최대 {peak_pd:.3f}배 · 송신 {self.writes}회")

    def reject_forward(self, reason):
        self.deadline = 0.
        self.blocked = True
        self.send(f"status blocked 첫 전진 거부 · {reason} · B0 속도 0 유지 · 키 반복 입력 취소")

    def command(self):
        if self.released:
            return "stop"
        now = self.clock()
        if self.owned and now >= self.owner_until:
            raise RuntimeError("FSM 1000 확인 만료")
        if now >= self.deadline:
            self.deadline = 0.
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
            if packet == b"revoke":
                self.owned = False
                self.closing = True
                self.deadline = 0.
            elif packet == b"k":
                self.deadline = 0.
                self.blocked = False
                stopped = True
            elif self.enabled and len(fields) == 2 and fields[0] == b"owner":
                until = float(fields[1])
                if not now < until <= self.clock()+PULSE_SECONDS or until < self.owner_until:
                    raise RuntimeError("제어권 확인 만료 또는 역순")
                self.owner_until, self.owned = until, True
            elif self.started and not self.releasing and len(fields) == 3 and fields[0] == b"i":
                if stopped or self.blocked:
                    continue
                until, speed = map(float, fields[1:])
                if not (now < until <= self.clock()+PULSE_SECONDS and until >= self.deadline
                        and 0 < speed <= MAX_STRAIGHT_SPEED):
                    raise RuntimeError("전진 입력 기한 또는 속도 오류")
                self.deadline, self.speed = until, speed
            elif self.started and packet == b"return":
                self.deadline = 0.
                self.releasing = True
            else:
                raise RuntimeError("준비 전 또는 잘못된 입력")
        if self.closing and not self.owned:
            return "stop"
        return "forward" if self.deadline else "hold"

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
        if self.closing:
            self.owned = False
        elif not self.started:
            self.started = True
            self.send("active")
        return True


def run(link, interface, domain):
    import pc2_stairs as pc

    policy = pc.B0(pc.bundle(pc.BUNDLE), "cuda")
    pc.check_sdk(policy)
    if link.command() == "stop":
        return
    pc.static_snapshot(interface, domain, allowed_fsms=(B0_ENTRY_FSM,))
    if link.command() == "stop":
        return
    with pc.sensors(interface, domain, policy.normalize, continuous=True) as sources:
        link.output = UserOutput()
        try:
            pc.run_stairs(policy, *sources, link)
        finally:
            link.output.close()


def main(args):
    # An already-open terminal treats "ready" as permission for UserCtrl.
    # Never let that protocol start a new worker after an in-place update.
    if len(args) == 3:
        with socket.socket(fileno=int(args[0])) as channel:
            channel.send("error 구버전 텔레옵은 B0 속도 0 제어와 호환되지 않음 · 인계 없음".encode())
        return 1
    if len(args) != 4 or args[0] != "--b0-policy":
        return 2
    with socket.socket(fileno=int(args[1])) as channel:
        link = Link(channel)
        try:
            run(link, args[2], int(args[3]))
        except Exception as exc:
            try:
                link.send("error " + str(exc)[:400])
            except OSError:
                pass
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
