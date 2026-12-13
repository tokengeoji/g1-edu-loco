"""Render the measured native panels and explicit denominators for the jsj experiment ledger."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parent
dest=Path(sys.argv[1])
full=json.loads((root/"matched-audit.json").read_bytes())
for panel in full["panels"]:panel.pop("reset",None)
when=datetime.now(timezone.utc)
full.update(as_of_utc=when.isoformat(),panel_state_at_audit=json.loads((root/"state.json").read_bytes()))
(dest/"measured.json").write_text(json.dumps(full,indent=2,allow_nan=False)+"\n")
p=dest/"README.md";current=p.read_text()
tail=current[current.index("## 동일 조건"):]
labels={"parent311":"부모 311","adaptive315":"적응형 315","legacy315":"기존 315"}
courses={"up":"오르기","down":"내리기","continuous":"연속"}
head=["# Material PPO 311·315 고정 가중치 비교","",
 f'{when:%Y-%m-%d %H:%M} UTC 현재 전체 450회 중 {len(full["panels"])*75}회가 원시 접촉·행동 기록까지 검산됐다. '
 + ("두 시드의 세 모델 비교가 끝났다." if full["status"]=="complete" else "나머지 주행은 검증 중이다.")
 + " [조건별 기록과 검증 SHA-256](measured.json)","",
 "| 고정 가중치 · 시드 | 시도 | 계단 도달 | 첫 접촉 충돌 | 도달 중 첫 충돌 | 첫 단 안정 지지 달성 | 감시기 첫 단 통과 | 안전 완주 |",
 "|---|---:|---:|---:|---:|---:|---:|---:|"]
for seed in (31001,71173):
    for name in labels:
        panels=[x for x in full["panels"] if x["arm"]==name and x["seed"]==seed]
        if not panels:continue
        v=panels[0]["overall"]
        head.append(f'| {labels[name]} · {seed} | {v["trials"]} | {v["reached"]} | {v["first_collision"]} | {v["first_collision"]}/{v["reached"]} | {v["first_stable"]} | {v["ordered_first_support_clear"]} | {v["safe"]} |')
head+=["","첫 단 안정 지지 달성은 나중에 실패하더라도 첫 단에 순서대로 하중을 실은 주행을 센다. 감시기의 `ordered_first_support_clear`는 이후 첫 디딤면이나 하강 출발 모서리에 충돌한 경우도 제외한다. 표의 ‘도달 중 첫 충돌’은 도달 횟수를 분모로 사용한다. 나머지 결과는 전체 시도 수를 분모로 사용한다.","",
 "| 모델 · 시드 · 코스 | 시도 | 도달 | 첫 충돌 | 첫 단 지지 달성 | 감시기 첫 단 통과 | 둘째 단 지지 | 첫 구간 4단 지지 | 안전 완주 |",
 "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for x in sorted(full["panels"],key=lambda y:(y["seed"],list(labels).index(y["arm"]))):
    for k,lbl in courses.items():
        v=x["by_course"][k]
        head.append(f'| {labels[x["arm"]]} · {x["seed"]} · {lbl} | {v["trials"]} | {v["reached"]} | {v["first_collision"]} | {v["first_stable"]} | {v["ordered_first_support_clear"]} | {v["second_stable"]} | {v["four_levels"]} | {v["safe"]} |')
head.append("")
if full["status"] == "complete":
    head += ["## 두 시드를 합친 결과", "",
             "| 모델 | 시도 | 첫 충돌/계단 도달 | 첫 단 안정 지지 | 감시기 첫 단 통과 | 4단 | 안전 완주 | 측면 충돌 종료 | 지지발 미끄럼 종료 | 시간 초과 | 관절 한계 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, label in labels.items():
        v = full["aggregate"][name]["overall"]
        f = v["outcomes"]
        head.append(f'| {label} | {v["trials"]} | {v["first_collision"]}/{v["reached"]} | {v["first_stable"]} | {v["ordered_first_support_clear"]} | {v["four_levels"]} | {v["safe"]} | {f.get("foot_side_collision",0)} | {f.get("loaded_foot_slip",0)} | {f.get("deadline",0)} | {f.get("hardware_limit_exceeded",0)} |')
    head += ["", "세 모델 모두 안전 완주는 단독 하강에 집중됐다. 단독 상승과 연속 코스의 안전 완주는 모델별로 각각 0/50이었다. 5 cm·26 cm 오르막에서는 첫 단 안정 지지, 네 단 상승, 안전 완주가 모델별로 각각 0/2였다. 부모와 적응형의 해당 주행은 각 두 번 시간 초과였고 기존 방식은 한 번의 측면 충돌과 한 번의 시간 초과였다.", "",
             "추가 학습은 두 방식 모두 같은 부모에서 4회, 채택된 최적화 단계 80회였다. 각 정책이 수집한 실제 전이 수는 적응형 60,628개, 기존 방식 64,913개로 달랐다. 초기 영상이 같아도 모델이 움직인 뒤의 영상·진입 명령은 궤적에 따라 달라진다.", ""]
for pair in full["paired_preconditions"]:
    head.append(f'시드 {pair["seed"]}의 {labels[pair["arms"][0]]}·{labels[pair["arms"][1]]} 비교는 75/75의 초기 물리 상태·외부 속도·원본 스테레오 영상·정책 입력이 일치했다. 초기 관절 명령은 {pair["initial_actions_different_lanes"]}/75에서 달랐으며 최대 절대 차이는 {pair["max_abs_initial_action_delta"]:.7f}였다.')
head+=["",f'모든 저장 관절 명령을 CPU로 다시 계산했다. 검산한 정책 추론은 {sum(r["recomputed_cpu_actions"] for r in full["panels"]):,}회이며 29축 명령의 최대 절대 오차는 {max(r["max_abs_cpu_vs_gpu_action_error"] for r in full["panels"]):.9f}였다. [시드별 종료 원인과 주행별 원본](measured.json)',""]
p.write_text("\n".join(head)+"\n"+tail)
