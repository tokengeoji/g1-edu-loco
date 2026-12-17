#!/usr/bin/env python3
"""Compare two G1 isaac_vs_mujoco.csv snapshots, without modifying either run."""
import argparse
import csv
from html import escape
from math import isclose
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory

ENGINES = {"isaac": "Isaac Sim", "mujoco": "MuJoCo"}
MODELS = {"public_stair": "public_stair", "gpu0": "GPU 0", "gpu1": "GPU 1"}
CONDITIONS = ("panel", "course", "step_height_cm", "step_depth_cm", "expected_steps",
              "seed", "perturbation", "terrain_friction", "depth_delay_exposures")
REASONS = {"course_exit": "코스 이탈", "hardware_limit": "관절 한계", "fall": "낙상",
           "deadline": "시간 초과", "body_collision": "몸통 충돌", "complete": "완주"}
DIRECTION = {"up": "상행", "down": "하행", "continuous": "연속"}
MISSING = {"NA", "", "NaN", "N/A"}


def metric(row, engine):
    done = int(row[engine + "_completion"])
    steps, total = int(row[engine + "_passed_steps"]), int(row["expected_steps"])
    passed = float(row[engine + "_pass_rate"])
    reason = row[engine + "_termination_reason"]
    if (done not in (0, 1) or total <= 0 or not 0 <= steps <= total or (done and steps != total)
            or not isclose(steps / total, passed, abs_tol=.00005)
            or not reason or reason == "runtime_error"):
        raise ValueError(f"{engine}의 완주 여부, 단수 또는 종료 사유를 확인하세요")
    raw = row[engine + "_edge_cop_50hz_rate"]
    cop = None if raw in MISSING else float(raw)
    if cop is not None and not 0 <= cop <= 1:
        raise ValueError(f"{engine} CoP 침범률이 허용 범위를 벗어났습니다")
    return dict(done=done, passed=steps / total, steps=f"{steps}/{total}", reason=reason, cop=cop)


def read_run(path):
    names, conditions, rows = {}, {}, {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for n, row in enumerate(csv.DictReader(stream), 2):
            try:
                name, eid = row["model"], row["episode_id"]
                match = re.fullmatch(r"(gpu[01])_u[0-9]+", name)
                model = match[1] if match else name
                if not eid or (not match and name != "public_stair"):
                    raise ValueError("모델 이름 또는 환경 ID 오류")
                if names.setdefault(model, name) != name or (model, eid) in rows:
                    raise ValueError(f"중복 모델 또는 환경 {name}, {eid}")
                spec = {k:row[k] for k in CONDITIONS}
                for k in ("step_height_cm", "step_depth_cm", "expected_steps", "seed", "depth_delay_exposures"):
                    spec[k] = int(spec[k])
                spec["terrain_friction"] = float(spec["terrain_friction"])
                if spec["course"] not in DIRECTION or conditions.setdefault(eid, spec) != spec:
                    raise ValueError(f"{eid}의 모델별 환경 조건이 서로 다릅니다")
                rows[model, eid] = {e:metric(row, e) for e in ENGINES}
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path} {n}행 · {exc}") from exc
    if set(names) != set(MODELS) or len(conditions) != 8 or len(rows) != 24:
        raise ValueError(f"{path}에 모델 3개 × 동일한 8개 환경의 평가 결과가 필요합니다")
    return names, conditions, rows


def stats(group):
    edges = [m["cop"] for m in group if m["cop"] is not None]
    return dict(completions=sum(m["done"] for m in group),
                mean_pass_rate=mean(m["passed"] for m in group),
                mean_cop_50hz_rate=mean(edges) if edges else None, cop_episodes=len(edges))


def compare(before, after):
    base, cases, left = before
    current, other, right = after
    if set(cases) != set(other):
        raise ValueError(f"두 파일의 환경 ID가 다릅니다 · {set(cases) ^ set(other)}")
    for eid, spec in cases.items():
        changed = [k for k in CONDITIONS if spec[k] != other[eid][k]]
        if changed:
            raise ValueError(f"{eid}의 평가 조건이 다릅니다 · {', '.join(changed)}")
    summary = []
    for engine in ENGINES:
        for model in MODELS:
            delta = {eid:right[model,eid][engine]["done"] - left[model,eid][engine]["done"] for eid in cases}
            a, b = [stats([run[model,eid][engine] for eid in cases]) for run in (left, right)]
            row = dict(engine=engine, model=model, baseline_model=base[model], current_model=current[model],
                       episodes=len(cases), baseline_completions=a["completions"], current_completions=b["completions"],
                       delta_completions=b["completions"]-a["completions"])
            for key, unit in (("mean_pass_rate", "pass"), ("mean_cop_50hz_rate", "cop_50hz")):
                row["baseline_"+key] = a[key]
                row["current_"+key] = b[key]
                row["delta_"+unit+"_pp"] = None if None in (a[key], b[key]) else round((b[key]-a[key])*100, 8)
            row.update(baseline_cop_episodes=a["cop_episodes"], current_cop_episodes=b["cop_episodes"],
                       gained_episodes=", ".join(eid for eid,v in delta.items() if v==1),
                       lost_episodes=", ".join(eid for eid,v in delta.items() if v==-1))
            summary.append(row)
    return summary


def percent(x):
    return "—" if x is None else f"{x:.2%}"


def change(value, unit="", invert=False):
    if value is None:
        return "—"
    v = round(value, 2)
    css = "flat" if not v else "good" if (v > 0) != invert else "bad"
    number = f"{v:+.2f}" if unit else f"{v:+d}"
    return f'<strong class="{css}">{number if v else "0"}{unit}</strong>'


def label(spec):
    extra = ""
    if spec["depth_delay_exposures"]:
        extra = f" · 깊이 {spec['depth_delay_exposures']}프레임 지연"
    elif spec["terrain_friction"] != 1:
        extra = f" · 마찰 {spec['terrain_friction']:g}"
    return escape(f"{spec['panel']}  {spec['step_height_cm']}×{spec['step_depth_cm']} {DIRECTION[spec['course']]}{extra}")


def update(names):
    versions = [names[m].split("_")[-1].upper() for m in ("gpu0", "gpu1")]
    return versions[0] if len(set(versions)) == 1 else " / ".join(versions)


def summary_line(row, cases):
    def metric_cell(key, delta, invert=False):
        a, b = percent(row["baseline_"+key]), percent(row["current_"+key])
        return f'<td>{a} → <b>{b}</b></td><td>{change(row[delta], "%p", invert)}</td>'

    def courses(key):
        return "<br>".join(label(cases[eid]) for eid in row[key].split(", ") if eid) or "—"

    count = f'{row["baseline_completions"]}/8 → <b>{row["current_completions"]}/8</b>'
    old, new = row["baseline_model"], row["current_model"]
    name = MODELS[row["model"]]
    if row["model"] != "public_stair":
        name += f'<small>{old.split("_")[-1].upper()} → {new.split("_")[-1].upper()}</small>'
    valid = f'{row["baseline_cop_episodes"]} → {row["current_cop_episodes"]}'
    return f"""<tr><th scope="row">{name}</th><td>{count}</td><td>{change(row['delta_completions'])}</td>
    {metric_cell('mean_pass_rate','delta_pass_pp')}{metric_cell('mean_cop_50hz_rate','delta_cop_50hz_pp',True)}
    <td class="valid">{valid}</td><td class="courses good">{courses('gained_episodes')}</td>
    <td class="courses bad">{courses('lost_episodes')}</td></tr>"""


def detail(a, b):
    def status(r):
        reason = "완주" if r["done"] else escape(REASONS.get(r["reason"], r["reason"]))
        return f'<span class="{"pass" if r["done"] else "fail"}">{reason}</span>'
    diff = b["done"]-a["done"]
    flag = {1:"새로 완주", -1:"이번에 실패", 0:""}[diff]
    tint = {1:"gain", -1:"loss", 0:""}[diff]
    return f"""<td class="pair {tint}">{status(a)} → {status(b)} <b>{flag}</b>
    <small>통과 {a['steps']} → {b['steps']} &nbsp;·&nbsp; CoP {percent(a['cop'])} → {percent(b['cop'])}</small></td>"""


def report(before, after, summary):
    base, cases, left = before
    current, _, right = after
    title = f"{update(base)} → {update(current)}"
    sections = []
    for e, engine in ENGINES.items():
        totals = "".join(summary_line(r, cases) for r in summary if r["engine"] == e)
        headers = "".join(f"<th>{MODELS[m]}</th>" for m in MODELS)
        course_rows = []
        for eid, spec in cases.items():
            cells = "".join(detail(left[m,eid][e], right[m,eid][e]) for m in MODELS)
            course_rows.append(f'<tr><th scope="row">{label(spec)}<small>{escape(eid)}</small></th>{cells}</tr>')
        sections.append(f"""<section id="{e}">
        <h2>{engine}<span>{title}</span></h2>
        <div class="sheet"><table aria-label="{engine} 모델별 변화">
        <thead><tr><th>모델</th><th>완주</th><th>증감</th><th>단수 통과율</th><th>증감</th>
        <th>평균 CoP 침범률</th><th>증감</th><th>CoP 유효 환경</th><th class="courses">새로 완주</th><th class="courses">이전만 완주</th></tr></thead>
        <tbody>{totals}</tbody></table></div>
        <h3>환경별 판정 <small>높이 × 디딤면 깊이 (cm)</small></h3>
        <div class="sheet"><table aria-label="{engine} 8개 환경 상세" class="detail"><thead><tr>
        <th>환경</th>{headers}</tr></thead><tbody>{''.join(course_rows)}</tbody></table></div></section>""")
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 계단 보행 · {title}</title><style>{STYLE}</style></head>
<body><header><div class="wrap row">
<div><p>G1 계단 보행 평가</p><h1>체크포인트 비교 &nbsp; {title}</h1></div>
<nav><a href="isaac_gallery_standalone.html">영상 16개 보기 ↗</a>
<a href="isaac_vs_mujoco.csv" download>현재 결과 CSV ↓</a><a href="update_summary.csv" download>변화 요약 CSV ↓</a></nav>
</div></header><main class="wrap">
<div class="row intro"><nav><a href="#isaac">Isaac Sim</a><a href="#mujoco">MuJoCo</a></nav>
<p>각 칸은 이전 → 현재 순서입니다. <b class="good">개선</b>과 <b class="bad">악화</b>를 색으로 구분합니다.</p></div>
<p>같은 8개 환경에서 각 모델을 환경당 한 번씩 평가했습니다. 통과율은 통과 단수 ÷ 전체 단수의 환경별 평균입니다.
완주하려면 전 단을 통과한 뒤 도착 지점에서 1초 연속 정지해야 합니다.</p>
<p>모서리 침범률은 발의 압력중심(CoP)이 디딤판 안쪽 15 mm 경계를 넘은 비율입니다. 50 Hz로 측정하며, 일찍 종료한 코스는 지지 표본이 적으므로 완주 여부와 함께 확인하세요.</p>
{''.join(sections)}
<footer>완주 증감은 환경 수, 비율 증감은 퍼센트포인트(%p)입니다. CoP 평균은 표본이 있는 환경별 비율의 산술평균입니다.
유효 환경이 다르면 평균을 해석할 때 주의하세요. 대시(—)는 측정값이나 해당 코스가 없음을 뜻합니다.
공개 모델은 두 평가에서 같은 정책을 사용합니다. 두 엔진의 관절 한계 판정 방식이 다릅니다. Isaac Sim은 Warp 양안 깊이를 사용했습니다.</footer>
</main></body></html>"""


STYLE = """
:root{--ink:#162d42;--dim:#526b7e;--line:#dbe4ec;--green:#006e5e;--red:#a23821}
*{box-sizing:border-box}
html{scroll-padding:20px}
body{background:#f3f6f9;color:var(--ink);margin:0;font:14px/1.55 "Noto Sans CJK KR","Malgun Gothic",system-ui,sans-serif;word-break:keep-all;font-variant-numeric:tabular-nums}
.wrap{max-width:1600px;margin:auto;padding:0 clamp(12px,2.4vw,40px)}
.row,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.row{justify-content:space-between}
header{background:#11263b;color:white;padding:22px 0}
header p{color:#83e3d3;font-weight:700}
h1,h2,h3,p{margin:0}
h1{font-size:24px;letter-spacing:-.03em}
a{background:#24425b;padding:8px 13px;color:white;text-decoration:none;border-radius:7px;font-weight:600;font-size:13px}
a:last-child{background:#b8f1e4;color:#0d443b}
a:hover{text-decoration:underline}
.intro{padding:18px 0 12px}
.intro a{background:white;color:#174663;border:1px solid var(--line)}
main p,footer,small{color:var(--dim)}
h2{font-size:21px;border-left:5px solid #058674;padding-left:10px;margin:24px 0 12px}
#mujoco h2{border-left-color:#3f68b7}
h2 span,h3 small{display:inline;font-size:13px;color:var(--dim);margin-left:12px;font-weight:500}
h3{font-size:16px;margin:18px 0 10px}
.sheet{overflow-x:auto;border:1px solid var(--line);border-radius:12px;background:white}
table{width:100%;white-space:nowrap;border-spacing:0;font-size:13px;text-align:right}
td,th{padding:10px 13px;border-bottom:1px solid var(--line)}
thead th{background:#e8eff5;color:#415a71;font-size:12px}
tbody tr:last-child>*{border-bottom:0}
th:first-child,.courses,.detail{text-align:left}
th:first-child{position:sticky;left:0;background:#f8fafc;border-right:1px solid var(--line)}
thead th:first-child{background:#e8eff5}
.good,.pass,.gain b{color:var(--green)}
.bad,.loss b{color:var(--red)}
.flat,.valid,.fail{color:#53687b}
.courses{font-size:12px;line-height:1.6}
.detail td{border-right:1px solid var(--line)}
.detail td:last-child{border-right:0}
.pass{font-weight:700}
.gain{background:#e7f7f2}
.loss{background:#fff0eb}
.pair b{font-size:11px;margin-left:5px}
tbody tr:hover>*{box-shadow:inset 0 0 0 100px #23588508}
small{display:block;font-weight:400;font-size:12px;margin-top:3px}
footer{margin:22px 0 32px;padding-top:16px;border-top:1px solid var(--line);font-size:13px}
@media(max-width:720px){header{padding:15px 0}h1{font-size:19px}nav{gap:6px}a{padding:7px;font-size:12px}td,th{padding:8px}th:first-child{position:static}body{font-size:13px}}
"""


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("--baseline", "--current", "--out-dir"):
        cli.add_argument(arg, type=Path, required=True)
    args = cli.parse_args()
    try:
        before, after = read_run(args.baseline), read_run(args.current)
        summary = compare(before, after)
        page = report(before, after, summary)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out_dir) as td:
            html, csv_path = Path(td)/"update_comparison.html", Path(td)/"update_summary.csv"
            html.write_text(page, encoding="utf-8")
            with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
                writer.writeheader()
                writer.writerows(summary)
            for path in (html,csv_path):
                print(path.replace(args.out_dir/path.name))
    except (OSError, ValueError, KeyError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
