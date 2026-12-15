# Author: Codex (IIC)
"""Write a milestone report and training curves from the measured summaries."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"all":"전체", "up":"상행", "down":"하행", "continuous":"연속",
         "public":"공개 Stair", "ppo340":"Round 3 PPO 340", "ppo345":"Round 2 PPO 345"}


def render(root: Path, index: int):
    data = json.loads((root / f"report-{index}.json").read_text())
    with (root / f"updates-{index}.csv").open() as f:
        history = list(csv.DictReader(f))
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.5, 6.8), constrained_layout=True)
    xs = [int(r["update"]) for r in history]
    for axis, col, label in zip(axes[:2], ("value_loss", "value_explained_variance"), ("Value loss", "Explained variance")):
        axis.plot(xs, [float(r[col]) for r in history], color="#164b80", lw=1.5)
        axis.set_ylabel(label)
    for col, label, color in (("official_anchor_to_abs_policy_loss","|mean policy loss|","#9d412e"),
                              ("official_anchor_to_policy_abs","mean |minibatch policy loss|","#387459")):
        values = [float(r[col])*100 if r[col] else float("nan") for r in history[20:]]
        axes[2].plot(xs[20:], values, label=label, color=color, lw=1.5)
    axes[2].legend(title="Denominator", fontsize=8)
    axes[2].set_ylabel("Anchor ratio (%)")
    axes[2].set_xlabel("PPO update")
    for axis in axes:
        axis.axvspan(1,20,color="0.86",alpha=.6)
        axis.grid(axis="y", alpha=.25)
    fig.suptitle("G1 EDU stair PPO  |  shaded interval: critic-only updates")
    fig.savefig(root / f"training-{index}.png", dpi=150)
    plt.close(fig)
    lines = [f"# PPO {index}회 실측 보고", "",
             f"75레인, 누적 전이 {data['transitions']:,}개, 업데이트당 평균 {data['per_update']['mean']:,.0f}개. "
             f"업데이트당 범위는 {data['per_update']['min']:,}~{data['per_update']['max']:,}개다.",
             "", "## Critic과 공개 정책 앵커", "",
             "| 업데이트 | Critic 가치 손실 | 설명 분산 | 앵커 / 정책 손실 절댓값 | 직전 정책 대비 KL |",
             "|---:|---:|---:|---:|---:|"]
    for r in data["selected_updates"]:
        ratio = r["official_anchor_to_abs_policy_loss"]
        pct = "동결" if r["critic_only"] else "분모 0" if ratio is None else f"{100*ratio:.3f}%"
        lines.append(f"| {r['update']} | {r['value_loss']:.4f} | {r['value_explained_variance']:.4f} | {pct} | {r['post_update_exact_kl']:.5f} |")
    lines += ["", "가치 손실은 PPO의 클리핑된 학습 손실이다. 설명 분산은 각 업데이트 직후 해당 rollout의 return으로 측정했다. "
              "앵커 비율은 적용 계수를 곱한 앵커 손실을 보고된 평균 정책 손실의 절댓값으로 나눈 값이다. "
              "아래 그래프에는 미니배치별 정책 손실 절댓값을 먼저 평균한 분모도 표시한다.",
              "", f"![가치 손실·설명 분산·앵커 비율](training-{index}.png)", "",
              "## 엄격 종료 평가", "",
              "| 정책과 패널 | 방향 | 시행 | 첫 단 충돌 | 평균 단수 40 ms | 평균 단수 150 ms | 안전 완주 | 중심선 MAE (cm) | 요 MAE (°) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    def table(label, group):
        for k, r in group.items():
            n=r["n"]
            lines.append(f"| {label} | {NAMES[k]} | {n} | {r['collisions']}/{n} ({100*r['collisions']/n:.0f}%) | "
                         f"{r['step40']:.2f} | {r['step150']:.2f} | {r['safe']}/{n} | {100*r['lateral_mae_m']:.2f} | {r['yaw_mae_deg']:.2f} |")
    if index == 100:
        for k, group in data["baselines"].items():
            table(NAMES[k], group)
    for u, panels in data["panels"].items():
        table(f"PPO {u} · 고정 75", panels["fixed"])
        table(f"PPO {u} · 고정 중 5 cm", panels["fixed_5cm"])
        table(f"PPO {u} · {panels['stage_height_cm']:g} cm 출발위치 패널", panels["height_panel"])
        table(f"PPO {u} · 10단", panels["long"])
    lines += ["", "첫 단 충돌은 첫 디딤판 충돌과 하행 출발면 모서리 충돌을 합한 값이다. 고정 패널의 5 cm 부분집합은 방향별 5건, "
              "출발 위치를 바꾼 승급 패널은 방향별 25건이다.", ""]
    for u,p in data["panels"].items():
        lines.append(f"- PPO {u}의 고정 75조건에서 초기 깊이 이력이 공개 기준선과 바이트 단위로 일치한 조건은 {p['match_reset_depth']}/75다.")
    lines += ["", "## 승급 판정", "", "| PPO | 방향 | 첫 안정 지지율 | 예정 단수 대비 안정 통과율 | 안전 완주율 | 판정 후 높이 | 연속 충족 횟수 |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    for p in data["promotion"]:
        for k,r in p["by_course"].items():
            lines.append(f"| {p['update']} | {NAMES[k]} | {r['first_step_rate']:.0%} | {r['fraction_steps']:.1%} | "
                         f"{r['safe_rate']:.0%} | {p['next_height_cm']:g} cm | {p['streak']} |")
    lines += ["",f"[업데이트별 CSV](updates-{index}.csv) · [검산한 패널·해시·지표 JSON](report-{index}.json)"]
    (root / f"ppo-{index}.md").write_text("\n".join(lines)+"\n")
