# Author: Codex (IIC)
"""Bounded in-memory evidence for one handoff. File I/O only after the writer closes."""
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time

import numpy as np


class HandoffTrace:
    def __init__(self):
        # Correlate with external video once, without using wall time for control.
        start = time.monotonic_ns()
        unix_ns = time.time_ns()
        self.clock_anchor = dict(monotonic_ns=(start + time.monotonic_ns()) // 2,
                                 unix_ns=unix_ns)
        self.before = deque(maxlen=60)
        self.baseline = None
        self.after = []
        self.tail = deque(maxlen=600)  # Last three seconds at the nominal 200 Hz.
        self.current = None
        self.first = self.last = None
        self.max_gap = self.count = 0
        self.times = None
        self.source = None

    def request(self, requested):
        at = round(requested*1e9)
        self.times = dict(request_ns=at)
        self.baseline = next((row for row in reversed(self.before) if row["sample_ns"] <= at), None)

    def ownership(self, requested, accepted, confirmed):
        self.times = dict(request_ns=round(requested*1e9), accepted_ns=round(accepted*1e9),
                          confirmed_ns=round(confirmed*1e9))

    def sample(self, now, low, imu, state, sample, owned):
        # These are independent arrays from unpack_observation, never modified in place.
        self.current = dict(sample_ns=now, low_ns=low, imu_ns=imu, tick=state.tick,
                            modes=state.modes, motorstate=state.motorstate, sample=sample)
        if not owned:
            self.before.append(self.current)
        elif len(self.after) < 200:
            self.after.append(self.current)
        else:
            self.tail.append(self.current)

    def written(self, now, frame, source):
        self.current.update(write_ns=now, policy_sample_ns=source, frame=frame)
        if self.first is None:
            self.first = now
        else:
            self.max_gap = max(self.max_gap, now-self.last)
        self.last = now
        self.count += 1

    def summary(self):
        if not self.times or "confirmed_ns" not in self.times:
            return ""
        t = self.times
        rpc = (t["accepted_ns"]-t["request_ns"])/1e6
        fsm = (t["confirmed_ns"]-t["accepted_ns"])/1e6
        first = ("없음" if self.first is None else
                 f'{(self.first-t["confirmed_ns"])/1e6:.1f} ms')
        return (f"RPC {rpc:.1f} ms · 응답→1000 {fsm:.1f} ms · 1000→첫 쓰기 {first}"
                f" · 송신 {self.count}회 · 최대 간격 {self.max_gap/1e6:.1f} ms")

    @staticmethod
    def record(row):
        q, dq, tau, quat, gyro = row["sample"]
        result = {k: v for k, v in row.items()
                  if k.endswith("_ns") or k in ("tick", "command", "step_phase")}
        if "speed_m_s" in row:
            result["speed_m_s"] = float(row["speed_m_s"])
        result.update(q=q.tolist(), dq=dq.tolist(), tau_est=tau.tolist(), wxyz=quat.tolist(),
                      gyro=gyro.tolist(), motor_mode=list(row["modes"]),
                      motorstate=np.frombuffer(row["motorstate"], np.uint32).tolist())
        if "frame" in row:
            f = row["frame"]
            # Estimated PD demand, distinct from measured torque and from a DDS ack.
            pd = f.kp*(f.q-q) + f.kd*(f.dq-dq) + f.tau
            result.update(target=f.q.tolist(), demand_nm=pd.tolist())
        return result

    def save(self, reason, root=Path("/workspace/runs")):
        if not self.times:
            return
        path = Path(tempfile.mkdtemp(prefix="b0-handoff-", dir=str(root)))
        rows = [*self.before, *self.after, *self.tail]
        if self.baseline is not None and all(row is not self.baseline for row in self.before):
            rows.insert(0, self.baseline)
        with (path/"handoff.json").open("x") as stream:
            json.dump(dict(clock="monotonic_ns", clock_anchor=self.clock_anchor,
                           order="sdk", times=self.times,
                           writes=self.count, max_gap_ns=self.max_gap, end=reason,
                           samples=[self.record(row) for row in rows]),
                      stream, ensure_ascii=False, allow_nan=False)
        return path


def inspect_handoff(folder, root=Path("/workspace/runs")):
    """Compare input samples without guessing when the firmware applied a command."""
    if folder == "latest":
        path = max(root.glob("b0-handoff-*/handoff.json"),
                   key=lambda p: p.stat().st_mtime_ns, default=None)
        if path is None:
            return "저장된 B0 인계 기록 없음"
    else:
        path = Path(folder)/"handoff.json"
    data = json.loads(path.read_text())
    t, rows = data["times"], data["samples"]
    if data["clock"] != "monotonic_ns" or data["order"] != "sdk":
        raise ValueError("인계 기록 시간 또는 관절 순서 오류")
    lines = [f'{path.parent.name} · 종료 사유 {data["end"]}',
             f'DDS 쓰기 {data["writes"]}회 · 최대 간격 {data["max_gap_ns"]/1e6:.2f} ms']
    if "clock_anchor" in data:
        anchor = data["clock_anchor"]
        request_ns = anchor["unix_ns"] + (t["request_ns"] - anchor["monotonic_ns"])
        utc = datetime.fromtimestamp(request_ns / 1e9, timezone.utc)
        lines.append(f'인계 요청 추정 시각 {utc.isoformat(timespec="milliseconds")}')
    if "exit_fsm" in t:
        lines.append(f'제어권 이탈 관측 FSM={t["exit_fsm"]} · 복귀 원인 미확인')
    if "confirmed_ns" not in t:
        return "\n".join(lines + ["FSM 1000 확인 시각 없음"])
    lines.append(f'RPC {(t["accepted_ns"]-t["request_ns"])/1e6:.2f} ms · '
                 f'응답→1000 {(t["confirmed_ns"]-t["accepted_ns"])/1e6:.2f} ms')
    first = next((r for r in rows if "write_ns" in r), None)
    if first is None:
        return "\n".join(lines + ["첫 DDS 쓰기 기록 없음"])
    written = first["write_ns"]
    lines.append(f'1000→첫 쓰기 {(written-t["confirmed_ns"])/1e6:.2f} ms · 관절 적용 시각 미확인')
    before = next((r for r in reversed(rows) if r["low_ns"] <= t["request_ns"]), None)
    after = next((r for r in rows if r["low_ns"] > written), None)
    lines.append("관절 · 인계 전 추정 / 첫 PD 요구 / 첫 쓰기 후 추정 (Nm) · 이후 mode / motorstate")
    for i, name in ((3, "왼 무릎"), (9, "오른 무릎"), (4, "왼 발목 pitch"), (10, "오른 발목 pitch"),
                    (5, "왼 발목 roll"), (11, "오른 발목 roll")):
        pre = f'{before["tau_est"][i]:.2f}' if before else "?"
        post = f'{after["tau_est"][i]:.2f}' if after else "?"
        flags = f'{after["motor_mode"][i]} / {after["motorstate"][i]:#x}' if after else "?"
        lines.append(f'{name} · {pre} / {first["demand_nm"][i]:.2f} / {post} · {flags}')
    if after:
        lines.append(f'첫 쓰기→다음 LowState 수신 {(after["low_ns"]-written)/1e6:.2f} ms')
    return "\n".join(lines)
