# Author: Codex (IIC)
"""B0 policy loop for a local teleop session. No recorder or motor transport."""
import socket
import sys
import time


class InactiveOutput:
    """Use the verified HG layout in memory only. No channel, enable bit or writer."""

    def __init__(self):
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as Message
        from unitree_sdk2py.utils.crc import CRC

        self.msg, self.crc = Message(), CRC()
        self.msg.mode_pr, self.msg.mode_machine = 0, 5
        if len(self.msg.motor_cmd) != 35 or any(m.mode for m in self.msg.motor_cmd):
            raise RuntimeError("비활성 HG 메시지 초기화 실패")

    def stage(self, frame):
        for j in range(29):
            motor = self.msg.motor_cmd[j]
            motor.q = float(frame.q[j])
            motor.dq = float(frame.dq[j])
            motor.kp = float(frame.kp[j])
            motor.kd = float(frame.kd[j])
            motor.tau = float(frame.tau[j])
        self.msg.crc = self.crc.Crc(self.msg)


class Link:
    def __init__(self, sock, clock=time.monotonic):
        self.sock, self.clock = sock, clock
        self.sock.setblocking(False)
        self.enabled = False
        self.deadline = 0.

    def send(self, message):
        self.sock.send(message.encode("utf8"))

    def ready(self):
        self.send("ready")
        self.enabled = True

    def progress(self, phase, decisions, peak_pd):
        self.send(f"status {phase} · B0 {decisions}회 · 최대 가상 토크 {peak_pd:.3f}배")

    def command(self):
        now = self.clock()
        if self.deadline and now >= self.deadline:
            raise RuntimeError("전진 입력 1초 만료")
        while True:
            try:
                packet = self.sock.recv(64)
            except BlockingIOError:
                break
            if not packet:
                return "stop"
            if not self.enabled or not packet.startswith(b"i "):
                raise RuntimeError("준비 전 또는 잘못된 입력")
            until = float(packet[2:])
            if not now < until <= self.clock()+1. or until < self.deadline:
                raise RuntimeError("전진 입력 만료 또는 역순")
            self.deadline = until
        return "forward" if self.deadline else "hold"


def run(link, interface, domain):
    import pc2_stairs as pc

    policy = pc.B0(pc.bundle(pc.BUNDLE), "cuda")
    pc.check_sdk(policy)
    link.stage = InactiveOutput().stage
    if link.command() == "stop":
        return
    pc.static_snapshot(interface, domain)
    if link.command() == "stop":
        return
    with pc.sensors(interface, domain, policy.normalize, continuous=True) as sources:
        pc.run_stairs(policy, *sources, link)


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        link = Link(channel)
        try:
            run(link, sys.argv[2], int(sys.argv[3]))
        except Exception as exc:
            try:
                link.send("error " + str(exc)[:400])
            except OSError:
                pass
            sys.exit(1)
