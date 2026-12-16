#!/usr/bin/env python3
"""Build the G1 offline gallery from isaac_vs_mujoco.csv and local replay files."""
import argparse
from base64 import b64encode
import csv
from html import escape
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from urllib.parse import quote, unquote

from isaac_comparison import EPISODES, MODELS

HERE = Path(__file__).resolve().parent
ENGINES = {"isaac": "Isaac Sim", "mujoco": "MuJoCo"}
REASONS = {
    "complete": "완주", "fall": "낙상", "course_exit": "코스 이탈", "body_collision": "몸통 충돌",
    "hardware_limit": "관절 한계", "hardware_limit_exceeded": "관절 한계", "deadline": "시간 초과",
    "runtime_error": "실행 오류",
}
PROFILES = {
    "fixed-mujoco": "RTX 스테레오 깊이 카메라",
    "fixed-mujoco-stereo-raycast": (
        "NVIDIA Warp로 G1 USD 링크 메시를 30 Hz로 광선 추적한 뒤 학습 코드의 "
        "VectorStairDepth.read로 스테레오 깊이를 처리했습니다. RTX 카메라와의 동등성은 검증하지 않았습니다."
    ),
}
MISSING = ("NA", "", None)


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def outcome(row, engine):
    prefix = engine + "_"
    reason = row[prefix + "termination_reason"]
    done = int(row[prefix + "completion"])
    rate = row[prefix + "edge_cop_50hz_rate"]
    rate = None if rate in MISSING else float(rate)
    passed, total = int(row[prefix + "passed_steps"]), int(row["expected_steps"])
    fraction = float(row[prefix + "pass_rate"])
    if (done not in (0, 1) or not 0 <= passed <= total or total <= 0 or
            not math.isclose(fraction, passed / total, abs_tol=1e-6) or
            (rate is not None and not 0 <= rate <= 1)):
        raise ValueError(f"Invalid {engine} metrics for {row['episode_id']}, {row['model']}")
    return dict(done=done, label="완주" if done else REASONS.get(reason, reason),
                raw=row.get(prefix + "raw_outcome") or reason, steps=f"{passed}/{total}",
                fraction=fraction, cop=rate, edges=row[prefix + "edge_cop_50hz_count"],
                supports=row[prefix + "edge_cop_50hz_supports"],
                hold=row[prefix + "strict_hold_ticks"], seconds=float(row[prefix + "sim_time_s"]))


def mujoco_sources(root):
    """Read only the JSON literal in the previous gallery. Never evaluate its JavaScript."""
    page = root / "compare_gallery.html"
    if not page.is_file():
        return {}
    data = page.read_text(encoding="utf-8").partition("const ITEMS = ")[2]
    items, _ = json.JSONDecoder().raw_decode(data.lstrip())
    return {item["episode_id"]: item for item in items}


def video(root, path, poster, fps):
    def local(name, ext):
        if not name or Path(name).suffix.lower() != ext:
            return None
        p = (root / name).resolve()
        if root not in p.parents or not p.is_file() or not p.stat().st_size:
            return None
        return quote(p.relative_to(root).as_posix())
    return dict(src=local(path, ".mp4"), poster=local(poster, ".jpg"), fps=fps)


def load_episodes(root):
    rows = {}
    with (root / "isaac_vs_mujoco.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["episode_id"], row["model"]
            if key in rows:
                raise ValueError(f"Duplicate comparison row {key}")
            rows[key] = row
    expected = {(eid, model) for eid in EPISODES for model in MODELS}
    if set(rows) != expected:
        raise ValueError(f"Unexpected or missing comparison rows: {set(rows) ^ expected}")
    old = mujoco_sources(root)
    episodes = []
    for eid in EPISODES:
        group = [rows[eid, m] for m in MODELS]
        first = group[0]
        for name in ("panel", "course", "step_height_cm", "step_depth_cm", "expected_steps",
                     "terrain_friction", "depth_delay_exposures", "seed", "perturbation"):
            if any(r[name] != first[name] for r in group):
                raise ValueError(f"Inconsistent {name} across models for {eid}")
        kind = {"up": "상행", "down": "하행", "continuous": "연속 4+4단"}[first["course"]]
        delay, friction = int(first["depth_delay_exposures"]), float(first["terrain_friction"])
        note = (f"깊이 {delay}프레임 지연" if delay else "저마찰" if friction < 1 else
                "중앙 진입" if first["panel"] == "A" else "")
        label = f"{first['step_height_cm']}×{first['step_depth_cm']} cm {kind}"
        detail = f"{first['expected_steps']}단 · 마찰 {friction:g} · 30 Hz 깊이 지연 {delay}프레임"
        seeds = {"mujoco": first["seed"]}
        record = root / "isaac" / MODELS[0] / f"{eid}.json"
        if record.is_file():
            seeds["isaac"] = json.loads(record.read_text(encoding="utf-8")).get("batch_seed")
        previous = old.get(eid, {})
        if previous.get("models") and [x["model"] for x in previous["models"]] != list(MODELS):
            raise ValueError(f"Unexpected MuJoCo model order for {eid}")
        clips = {
            "isaac": video(root, f"isaac/videos/{eid}.mp4", f"isaac/videos/{eid}.jpg", 30),
            "mujoco": video(root, previous.get("video", f"compare_grids/{eid}_compare.mp4"),
                            previous.get("poster", f"compare_grids/{eid}_poster.jpg"), 25),
        }
        models = [dict(name=r["model"], profile=r["isaac_engine_profile"], commit=r["isaac_commit"],
                       **{e: outcome(r, e) for e in ENGINES}) for r in group]
        episodes.append(dict(eid=eid, panel=first["panel"], title=label, note=note,
                             detail=detail, seeds=seeds, models=models, clips=clips))
    return episodes


def summary(episodes):
    cards = []
    for i, name in enumerate(MODELS):
        chart = []
        for engine, label in ENGINES.items():
            values = [ep["models"][i][engine] for ep in episodes]
            rates = [v["cop"] for v in values if v["cop"] is not None]
            completed = sum(v["done"] for v in values)
            avg_pass = percent(mean(v["fraction"] for v in values))
            avg_edge = percent(mean(rates) if rates else None)
            chart.append(f"""<div class="stats {engine}">
                <b>{label}</b><span>{completed}/{len(values)}</span>
                <span>{avg_pass}</span><span title="유효 환경 {len(rates)}개">{avg_edge}</span>
            </div>""")
        label = "저자 공개 계단 정책" if name == "public_stair" else "추가 학습 · 100회 업데이트"
        cards.append(f"""<article><h3>{name} <small>{label}</small></h3>
            <div class="stats labels"><span>환경별 평균</span><span>완주</span><span>통과율</span><span>CoP 침범률</span></div>
            {''.join(chart)}</article>""")
    return "".join(cards)


def table(episodes):
    groups = []
    for i, ep in enumerate(episodes):
        rows = []
        for j, m in enumerate(ep["models"]):
            cells = []
            if not j:
                cells.append(f"""<th rowspan="3" scope="rowgroup">
                    <button class="jump" data-index="{i}" title="비교 영상 재생">
                    <span>{escape(ep['panel'])} · {escape(ep['title'])}</span>
                    <small>{escape(ep['note']) or '기본 조건'} ↗</small></button></th>""")
            cells.append(f'<th scope="row">{escape(m["name"])}</th>')
            for engine in ENGINES:
                d = m[engine]
                status = "pass" if d["done"] else "fail"
                counts = f"{d['edges']}/{d['supports']}" if d["cop"] is not None else "유효 표본 없음"
                hold = "—" if d["hold"] in MISSING else str(d["hold"])
                cells.append(f"""<td class="{engine} status {status}" title="{escape(d['raw'])}">{escape(d['label'])}</td>
                    <td class="{engine}">{d['steps']}</td>
                    <td class="{engine}" title="{escape(counts)}">{percent(d['cop'])}</td>
                    <td class="{engine}">{escape(hold)}</td><td class="{engine}">{d['seconds']:.3f}</td>""")
            rows.append("<tr>" + "".join(cells) + "</tr>")
        groups.append(f'<tbody data-index="{i}">' + "".join(rows) + "</tbody>")
    return "".join(groups)


def write_standalone(root, page, episodes):
    """Keep binary data out of the main JSON. The browser decodes one active clip at a time."""
    dest = root / "isaac_gallery_standalone.html"
    csv = b64encode((root / "isaac_vs_mujoco.csv").read_bytes()).decode("ascii")
    page = page.replace('href="isaac_vs_mujoco.csv"', f'href="data:text/csv;base64,{csv}"')
    top, bottom = page.split("<!-- MEDIA -->")
    sources = dict.fromkeys(
        name for ep in episodes for clip in ep["clips"].values()
        for name in (clip["src"], clip["poster"]) if name
    )
    stream = NamedTemporaryFile(dir=root, mode="w", encoding="utf-8", delete=False)
    try:
        with stream:
            stream.write(top)
            for name in sources:
                stream.write(f'<script type="application/octet-stream" id="media-{escape(name)}">')
                with (root / unquote(name)).open("rb") as media:
                    # All chunks except the last must be an integer number of Base64 triplets.
                    for chunk in iter(lambda: media.read(3 * 131072), b""):
                        stream.write(b64encode(chunk).decode("ascii"))
                stream.write("</script>\n")
            stream.write(bottom)
        Path(stream.name).replace(dest)
    finally:
        Path(stream.name).unlink(missing_ok=True)
    return dest


def build(root, standalone=False):
    root = Path(root).resolve()
    episodes = load_episodes(root)
    profiles = sorted({m["profile"] for ep in episodes for m in ep["models"]})
    commits = sorted({m["commit"][:12] for ep in episodes for m in ep["models"]})
    profile_note = " · ".join(PROFILES.get(k, "카메라 설정 확인 필요") for k in profiles)
    payload = json.dumps(episodes, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    page = (PAGE.replace("@@SUMMARY@@", summary(episodes)).replace("@@TABLE@@", table(episodes))
            .replace("@@PROFILE@@", escape(profile_note)).replace("@@COMMIT@@", escape(", ".join(commits)))
            .replace("@@DATA@@", payload))
    path = root / "isaac_gallery.html"
    path.write_text(page, encoding="utf-8")
    for engine, label in ENGINES.items():
        ready = sum(bool(ep["clips"][engine]["src"]) for ep in episodes)
        print(f"{label}: {ready}/{len(episodes)} MP4")
    if standalone:
        print(write_standalone(root, page, episodes))
    return path


PAGE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 계단 보행 평가 · Isaac Sim과 MuJoCo</title>
<style>
:root{--ink:#172b41;--soft:#586c80;--border:#dbe3ea;--base:#f2f5f8;--isaac:#00695e;--mj:#315fb6;--white:#fff;--head:#112437;--normal:#e9f6f2}
*{box-sizing:border-box}
html{scroll-padding:20px}
body{margin:0;background:var(--base);color:var(--ink);font:14px/1.5 "Noto Sans CJK KR","Malgun Gothic",system-ui,sans-serif;font-variant-numeric:tabular-nums;word-break:keep-all}
button,a,input{font:inherit;color:inherit}
button,a{cursor:pointer}
button{background:none;border:0;padding:0;text-align:left}
a{text-decoration:none}
a:hover{text-decoration:underline}
button:focus-visible,a:focus-visible,video:focus-visible{outline:3px solid #f6aa39;outline-offset:2px}
button:disabled{opacity:.4;cursor:default}
[hidden]{display:none!important}
h1,h2,h3,p{margin:0}
h1{font-size:22px;letter-spacing:-.04em}
h2{font-size:19px;letter-spacing:-.035em}
h3{font-size:15px}
.wrap{max-width:1912px;margin:auto;padding:0 clamp(14px,2.2vw,42px)}
.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.spread{justify-content:space-between}
header{background:var(--head);color:white}
header>.wrap{min-height:78px;padding-block:14px}
header small{color:#bed0dd;font-size:12px}
.logo{flex:none;width:40px;height:40px;border-radius:12px;background:#204055;color:#7ceed6;padding:7px}
.actions{font-size:13px;gap:20px}
.download{background:#bcf2e6;color:#0d3e37;padding:8px 14px;border-radius:7px;font-weight:700}
main.wrap{padding-block:22px 36px}
.card,article{background:var(--white);border:1px solid var(--border);border-radius:14px;min-width:0}
.grid{display:grid;grid-template-columns:clamp(244px,19vw,300px) minmax(0,1fr);gap:18px;align-items:start}
aside{padding:16px 12px}
aside h2{font-size:15px;padding:0 6px 12px}
aside h2 span{font-size:13px;color:var(--soft);font-weight:500}
#choices{display:grid;gap:6px}
.choice{padding:10px 12px;border:1px solid transparent;border-radius:9px;display:grid;grid-template-columns:34px 1fr;gap:10px;align-items:center;color:#24435a;width:100%}
.choice .panel{background:#f0f4f7;color:var(--soft);border-radius:7px;font-size:12px;text-align:center;padding:7px 0;font-weight:700}
.choice strong,.choice small{display:block;line-height:1.4}
.choice small{color:var(--soft);font-size:12px;margin-top:3px}
.choice:hover{background:#f5f9fb}
.choice[aria-current=true]{border-color:#68bcac;background:var(--normal);color:#04554d}
.choice[aria-current=true] .panel{background:var(--isaac);color:white}
.watch{overflow:hidden}
.bar{padding:14px 18px}
#detail{font-size:12.5px;color:var(--soft);margin-top:3px}
.tabs{display:flex;padding:4px;background:#ecf1f5;border-radius:9px;gap:3px}
.tabs button,#rates button,.ctrl{font-weight:600;white-space:nowrap;font-size:13px;border-radius:6px;padding:6px 11px}
.tabs button[aria-pressed=true]{color:white;background:var(--isaac)}
.tabs #mj[aria-pressed=true]{background:var(--mj)}
.origin{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));padding:9px 0;background:#e7f6f1;color:var(--isaac);font-size:13px}
[data-engine=mujoco] .origin{background:#eaf1ff;color:var(--mj)}
.origin div{padding:0 15px;overflow-wrap:anywhere}
.origin div+div{border-left:1px solid #c7d9e0}
.origin small{display:block;color:#415972;font-size:11.5px}
.provenance{border-top:1px solid var(--border);padding:10px 16px;font-size:13px;line-height:1.7;overflow-wrap:anywhere}
.provenance a{color:#175a8f;text-decoration:underline;text-underline-offset:2px}
.provenance code{font-size:12.5px;color:#24435a}
.provenance small{display:block;font-size:12px;color:var(--soft)}
.comparison{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.comparison article{border-top:3px solid var(--isaac)}
.comparison article+article{border-color:var(--border);border-top-color:var(--mj)}
.comparison h3{color:var(--isaac);font-family:inherit;font-size:15px}
.comparison article+article h3{color:var(--mj)}
.comparison p{font-size:13px;line-height:1.65;margin-top:6px}
.comparison b{margin-right:8px}
#stage{position:relative;background:#0b1620;display:grid;place-items:center;aspect-ratio:3/1}
video{width:100%;height:100%;position:absolute;inset:0;object-fit:contain;display:block}
#problem{color:white;padding:18px;text-align:center}
.controls{padding:10px 16px;gap:8px;font-size:13px}
.controls .row{gap:6px}
.ctrl,#rates button{background:#f2f5f8;color:#344f66;padding:5px 9px}
#rates button[aria-pressed=true],.ctrl[aria-pressed=true]{background:#25465d;color:white}
.ctrl:hover,#rates button:hover{box-shadow:inset 0 0 0 1px #7a99aa}
#file{color:var(--isaac);font-weight:700;margin-left:5px}
.tag{font-size:12px;color:var(--soft)}
#lanes,.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}
#lanes{border-block:1px solid var(--border);background:#fafcfd}
.lane{padding:11px 15px}
.lane+.lane{border-left:1px solid var(--border)}
.lane small{color:var(--soft);display:block;margin-top:4px;font-size:12.5px}
.lane span{font-weight:700;font-size:12.5px}
.pass{color:#047356}
.fail{color:#995012}
#caption{color:var(--soft);font-size:12.5px;padding:10px 16px;overflow-wrap:anywhere}
.section-head{margin:24px 0 12px}
.cards{gap:14px}
article{padding:16px 18px}
article h3{font:700 16px ui-monospace,monospace}
article h3 small{font:500 12px/1.4 "Noto Sans CJK KR",system-ui,sans-serif;color:var(--soft)}
.stats{display:grid;grid-template-columns:1.25fr .7fr 1fr 1.1fr;text-align:right;gap:6px;padding-top:8px}
.stats.labels{margin:6px 0 0;color:var(--soft);font-size:12px}
.stats>*:first-child{text-align:left}
.stats.isaac b,thead .isaac{color:var(--isaac)}
.stats.mujoco b,thead .mujoco{color:var(--mj)}
.stats span:nth-child(2):not(:first-child){font-weight:700}
.stats.labels span{font-weight:500!important}
.filter{font-size:13px;cursor:pointer}
.filter input{vertical-align:middle;accent-color:var(--isaac)}
.scroll{max-height:700px;overflow:auto}
table{border-spacing:0;width:100%;font-size:13px;text-align:right;white-space:nowrap}
th,td{padding:8px 11px;border-bottom:1px solid #e5ebef}
thead{position:sticky;top:0;z-index:2;background:#e9eff4}
thead th{font-size:12.5px;border-color:#d6e0e7}
thead tr:first-child th[colspan]{text-align:center;letter-spacing:.01em;font-size:14px}
thead tr:first-child th[rowspan],tbody th,.status,thead tr:nth-child(2) th:nth-child(5n+1){text-align:left}
tbody th{font-size:13px}
tbody th[scope=rowgroup],.status,thead th[colspan],thead tr:nth-child(2) th:nth-child(5n+1){border-left:1px solid var(--border)}
tbody:nth-of-type(even){background:#f9fbfc}
tbody.selected{background:#e7f6f1}
tbody.selected th[scope=rowgroup]{box-shadow:inset 4px 0 var(--isaac)}
[data-engine=isaac] tbody.selected td.isaac{background:#d4efe6}
[data-engine=mujoco] tbody.selected td.mujoco{background:#dae7ff}
tbody tr:hover{background:#edf3f9}
.jump span,.jump small{display:block}
.jump small{color:var(--soft);font-size:12px;font-weight:500;margin-top:4px}
.jump:hover span,.selected .jump span{color:var(--isaac);text-decoration:underline}
.status{font-weight:600}
.notes{font-size:13px;color:var(--soft);margin-top:16px;line-height:1.75;overflow-wrap:anywhere}
.notes b{color:var(--ink);margin-right:8px}
.notes p+p{margin-top:4px}
footer{margin-top:20px;border-top:1px solid var(--border);padding-top:12px;font-size:12px;color:var(--soft)}
@media(max-width:1170px){
 .grid{grid-template-columns:minmax(0,1fr);gap:12px}
 aside.card{padding:0;background:transparent;border:0}
 aside h2{display:none}
 #choices{display:flex;overflow-x:auto;scroll-snap-type:x proximity;padding:3px 3px 8px;gap:8px}
 .choice{background:white;border-color:var(--border);flex:0 0 206px;scroll-snap-align:start;padding:8px}
 .cards{gap:8px}
 article{padding:14px 12px}
 .stats{font-size:13px}
}
@media(max-width:850px){
 .cards,.comparison{grid-template-columns:1fr}
 .bar{padding:12px}
 .lane{padding:8px 10px}
 .lane .row{gap:4px}
 .lane small{font-size:12px}
 .controls{padding:8px 12px}
 .stats{font-size:14px}
}
@media(max-width:570px){
 body{font-size:13px}
 h1{font-size:19px}
 h2{font-size:17px}
 .wrap{padding-inline:10px}
 main.wrap{padding-top:10px}
 header>.wrap{gap:10px}
 .logo{width:32px;height:32px;padding:5px}
 .actions{width:100%;justify-content:space-between}
 .download{padding:5px 10px}
 .lane{padding:8px 5px;overflow-wrap:anywhere}
 .lane strong,.lane span,.lane small{font-size:11px}
 .lane .row{display:block}
 .lane span{display:block;margin-top:3px}
 .controls .row{gap:3px}
 #rates button,.ctrl{font-size:12px;padding:5px 7px}
 .tabs{width:100%}
 .tabs button{flex:1;text-align:center}
 .origin{font-size:11.5px}
 .origin div{padding:0 6px}
 .origin small{font-size:10.5px}
 .provenance{padding:9px 12px}
 .section-head{margin-top:18px}
 #caption,.notes{font-size:12px}
 th,td{padding:7px}
 #stage{min-height:145px}
}
</style>
</head>
<body data-engine="isaac">
<header>
 <div class="wrap row spread">
  <div class="row">
   <svg class="logo" aria-hidden="true" viewBox="0 0 28 28" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linejoin="round"><path d="M1 23h8v-7h8V9h9"/><circle cx="7" cy="7" r="3" fill="currentColor" stroke="none"/></svg>
   <div><h1>G1 계단 보행 평가</h1><small>Isaac Sim 5.1.0 · Isaac Lab 2.3.0 · MuJoCo 3.2.3</small></div>
  </div>
  <div class="row actions"><a href="#summary">모델별 요약</a><a href="#differences">엔진 차이</a><a href="#results">전체 결과</a>
   <a href="isaac_vs_mujoco.csv" class="download" download="isaac_vs_mujoco.csv">CSV 다운로드 ↓</a></div>
 </div>
</header>
<main class="wrap">
 <div class="grid" id="replays">
  <aside class="card"><h2 class="row spread">평가 환경 <span>8개</span></h2>
   <nav id="choices" aria-label="평가 환경"></nav>
  </aside>
  <section class="card watch" aria-label="비교 영상">
   <div class="row spread bar">
    <div aria-live="polite"><h2 id="title"></h2><p id="detail"></p></div>
    <div class="tabs" role="group" aria-label="보행을 계산한 시뮬레이터 선택">
     <button id="is" aria-pressed="true">Isaac Sim 물리</button>
     <button id="mj" aria-pressed="false">MuJoCo 물리</button>
    </div>
   </div>
   <div class="origin" aria-live="polite">
    <div><small>보행·접촉 계산</small><strong id="physics"></strong></div>
    <div><small>정책이 받은 깊이</small><strong id="depth-source"></strong></div>
    <div><small>영상 렌더링</small><strong id="render-source"></strong></div>
   </div>
   <div id="stage">
    <video id="player" controls muted playsinline preload="metadata" aria-label="세 모델의 보행 영상"></video>
    <p id="problem" hidden role="alert"></p>
   </div>
   <div class="controls row spread">
    <div class="row">
     <button class="ctrl" id="prev" aria-label="이전 환경">← 이전</button>
     <button class="ctrl" id="next" aria-label="다음 환경">다음 →</button>
     <button class="ctrl" id="loop" aria-pressed="false">반복</button>
     <a id="file" target="_blank" rel="noopener">MP4 열기 ↗</a>
    </div>
    <div class="row">
     <span class="tag">배속</span>
     <div id="rates" class="row" role="group" aria-label="재생 배속">
      <button data-rate=".25">0.25×</button><button data-rate=".5">0.5×</button>
      <button data-rate="1" aria-pressed="true">1×</button><button data-rate="2">2×</button>
     </div>
     <button class="ctrl" id="back" aria-label="한 프레임 이전">−1 프레임</button>
     <button class="ctrl" id="forward" aria-label="한 프레임 다음">+1 프레임</button>
    </div>
   </div>
   <div id="lanes"></div><p id="caption"></p>
   <div class="provenance">
    <b>왼쪽 · public_stair</b> &nbsp;
    <a href="https://project-instinct.github.io/hiking-in-the-wild/" target="_blank" rel="noopener noreferrer">Hiking in the Wild</a>
    저자가 공개한 <a href="https://github.com/project-instinct/InstinctLab/issues/26#issuecomment-3809805289" target="_blank" rel="noopener noreferrer">계단 특화 정책</a>
    <code>parkour_onboard_preview_stair</code> (ONNX)
    <small>두 환경 모두 저자 배포본의 가중치를 사용했습니다. 논문 최종 평가에 쓰인 가중치와 동일한지는 확인되지 않았습니다.</small>
   </div>
  </section>
 </div>
 <section id="summary">
  <div class="section-head row spread"><h2>모델별 요약</h2><span class="tag">모델마다 8개 환경에서 한 번씩 평가</span></div>
  <div class="cards">@@SUMMARY@@</div>
 </section>
 <section id="differences">
  <div class="section-head row spread"><h2>두 시뮬레이터의 차이</h2><span class="tag">공통 주기 · 물리 500 Hz · 정책 50 Hz · 깊이 30 Hz</span></div>
  <div class="comparison">
   <article><h3>Isaac Sim 5.1.0 · PhysX</h3>
    <p><b>영상</b>PhysX가 계산한 G1 링크 30개의 자세를 기록하고 MuJoCo로 그렸습니다. 영상 제작 중 보행을 다시 계산하지 않았습니다.</p>
    <p><b>정책</b>PyTorch로 실행했습니다. 공개 모델은 ONNX에서 읽은 가중치를, 두 U100 모델은 체크포인트에서 읽은 가중치를 사용했습니다.</p>
    <p><b>깊이</b>@@PROFILE@@</p>
    <p><b>종료</b>관절각이 한계에서 0.05 rad보다 더 벗어나거나 150틱 연속으로 한계를 넘으면 종료합니다. 속도·토크는 50틱 연속 초과 시 종료합니다.</p>
   </article>
   <article><h3>MuJoCo 3.2.3</h3>
    <p><b>영상</b>MuJoCo가 보행과 접촉을 계산하고, 저장한 관절 자세를 같은 엔진으로 그렸습니다.</p>
    <p><b>정책</b>세 모델 모두 ONNX Runtime으로 실행했습니다. 공개 모델은 저자 배포본을, 두 U100 모델은 변환한 ONNX를 사용했습니다.</p>
    <p><b>깊이</b>MuJoCo의 <code>mj_ray</code>로 좌우 시점의 거리를 측정하고 스테레오 깊이를 계산했습니다.</p>
    <p><b>종료</b>매 물리 스텝에서 관절각·속도·토크 한계를 검사하고 처음 초과한 스텝에서 종료합니다.</p>
   </article>
  </div>
  <p class="notes">두 평가의 완주율 차이에는 접촉 계산, 깊이 입력, 관절 한계 판정이 함께 영향을 줄 수 있습니다. 500틱은 시뮬레이션 시간 1초입니다.</p>
 </section>
 <section id="results">
  <div class="section-head row spread"><h2>환경별 결과 <span id="count" class="tag">24개 비교</span></h2>
   <label class="filter"><input type="checkbox" id="only"> 선택한 환경만 보기</label></div>
  <div class="card scroll" tabindex="0" role="region" aria-label="시뮬레이터별 평가 결과">
   <table>
    <thead>
     <tr><th rowspan="2" scope="col">환경 · 영상 보기</th><th rowspan="2" scope="col">모델</th>
      <th class="isaac" colspan="5" scope="colgroup">Isaac Sim</th><th class="mujoco" colspan="5" scope="colgroup">MuJoCo</th></tr>
     <tr>
      <th>판정</th><th>통과</th><th>CoP 침범률</th><th>정지 틱</th><th>시간 (초)</th>
      <th>판정</th><th>통과</th><th>CoP 침범률</th><th>정지 틱</th><th>시간 (초)</th>
     </tr>
    </thead>
    @@TABLE@@
   </table>
  </div>
  <div class="notes">
   <p><b>모서리 침범률</b>표는 두 시뮬레이터에서 50 Hz로 측정한 발의 압력중심(CoP)이 디딤판 가장자리 15 mm 안쪽의 허용 범위를 벗어난 비율을 보여줍니다. MuJoCo 영상 상단은 500 Hz 발바닥 외곽 기준입니다. 두 지표는 CSV에서 구분합니다.</p>
   <p><b>평균</b>통과율은 통과 단수를 전체 단수로 나눈 비율입니다. 통과율과 CoP 침범률은 유효한 환경별 비율의 산술평균입니다. 측정값이 없는 칸은 대시(—)로 표시합니다.</p>
  </div>
 </section>
 <footer class="row spread"><span>평가 코드 @@COMMIT@@</span><a href="#replays">영상으로 돌아가기 ↑</a></footer>
</main>
<!-- MEDIA -->
<script type="application/json" id="data">@@DATA@@</script>
<script>
"use strict";
const episodes=JSON.parse(document.getElementById("data").textContent);
const $=id=>document.getElementById(id);
const player=$("player"), choices=$("choices"), groups=[...document.querySelectorAll("tbody")];
let index=0, engine="isaac", rate=1, revision=0;
const urls=[];
function source(name,mime){
  const node=$("media-"+name);
  if(!node) return name;
  const text=node.textContent;
  let bytes;
  if(Uint8Array.fromBase64) bytes=Uint8Array.fromBase64(text);
  else {
    const raw=atob(text);
    bytes=new Uint8Array(raw.length);
    for(let i=0;i<raw.length;i++) bytes[i]=raw.charCodeAt(i);
  }
  const url=URL.createObjectURL(new Blob([bytes],{type:mime}));
  urls.push(url);
  return url;
}
function el(tag,text,cls) {
  const node=document.createElement(tag);
  node.textContent=text;
  if(cls) node.className=cls;
  return node;
}
const buttons=episodes.map((ep,i)=>{
  const button=el("button","","choice"), title=el("div","");
  title.append(el("strong",ep.title),el("small",ep.note||"기본 조건"));
  button.append(el("span",ep.panel,"panel"),title);
  button.title=ep.eid;
  button.onclick=()=>select(i,engine,true);
  choices.append(button);
  return button;
});
function highlight(){
  groups.forEach((group,i)=>{
    group.classList.toggle("selected",i===index);
    group.hidden=$("only").checked && i!==index;
  });
  $("count").textContent=($("only").checked?3:24)+"개 비교";
}
function error(text){
  $("problem").textContent=text;
  $("problem").hidden=false;
  player.hidden=true;
}
function select(i,kind,play){
  const token=++revision;
  index=(i+episodes.length)%episodes.length;
  engine=kind;
  const ep=episodes[index],clip=ep.clips[engine];
  document.body.dataset.engine=engine;
  buttons.forEach((b,j)=>b.setAttribute("aria-current",String(j===index)));
  if(choices.scrollWidth>choices.clientWidth){
    const rect=buttons[index].getBoundingClientRect(), box=choices.getBoundingClientRect();
    if(rect.left<box.left || rect.right>box.right) choices.scrollLeft+=rect.left-box.left-4;
  }
  $("title").textContent=[ep.panel,ep.title,ep.note].filter(Boolean).join(" · ");
  const seedLabel=kind==="isaac"?"배치 시드":"에피소드 시드";
  $("detail").textContent=ep.detail+(ep.seeds[kind]==null?"":" · "+seedLabel+" "+ep.seeds[kind]);
  $("is").setAttribute("aria-pressed",String(kind==="isaac"));
  $("mj").setAttribute("aria-pressed",String(kind==="mujoco"));
  $("lanes").replaceChildren(...ep.models.map(model=>{
    const metric=model[engine], column=el("div","","lane"), line=el("div","","row spread");
    const edge=metric.cop===null?"—":(metric.cop*100).toFixed(2)+"%";
    line.append(el("strong",model.name),el("span",metric.label,metric.done?"pass":"fail"));
    column.append(line,el("small",metric.steps+"단 · "+metric.seconds.toFixed(2)+"초 · CoP "+edge));
    return column;
  }));
  const profiles=[...new Set(ep.models.map(m=>m.profile))];
  const isaac=kind==="isaac";
  const camera=profiles.map(k=>({"fixed-mujoco":"RTX","fixed-mujoco-stereo-raycast":"NVIDIA Warp"}[k]||k)).join(" · ");
  $("physics").textContent=isaac?"Isaac Sim · PhysX":"MuJoCo 3.2.3";
  $("depth-source").textContent=(isaac?camera:"MuJoCo mj_ray")+" · 30 Hz";
  $("render-source").textContent="MuJoCo · "+clip.fps+" fps";
  $("caption").textContent=isaac
    ? "Isaac Sim에서 계산한 움직임을 MuJoCo로 그린 리플레이입니다. 영상과 표에는 같은 압력중심(CoP) 침범률을 표시합니다."
    : "MuJoCo에서 계산하고 렌더링한 리플레이입니다. 영상 속 침범률은 발바닥 외곽 기준이며 아래 표는 압력중심(CoP) 기준입니다.";
  player.setAttribute("aria-label",$("title").textContent+" · "+$("physics").textContent+" 보행 · MuJoCo 렌더링");
  highlight();
  player.pause();
  player.onerror=null;
  player.removeAttribute("poster");
  while(urls.length) URL.revokeObjectURL(urls.pop());
  player.hidden=false;
  $("problem").hidden=true;
  $("file").hidden=!clip.src;
  if(!clip.src){
    player.removeAttribute("src");
    player.load();
    $("file").removeAttribute("href");
    error("이 환경의 영상 파일이 없습니다. 아래 표에서 평가 결과를 확인하세요.");
    return;
  }
  if(clip.poster) player.poster=source(clip.poster,"image/jpeg");
  player.onerror=()=>{if(token===revision&&player.error) error("영상을 재생할 수 없습니다. 압축을 푼 폴더에서 MP4 파일을 확인하세요.")};
  player.src=source(clip.src,"video/mp4");
  $("file").href=player.src;
  player.defaultPlaybackRate=player.playbackRate=rate;
  if(play) player.play().catch(e=>{
    if(token===revision&&e.name!=="AbortError"&&!player.error)
      $("caption").textContent="브라우저의 재생 버튼을 눌러 주세요.";
  });
}
function step(direction){
  if(player.hidden||!Number.isFinite(player.duration)) return;
  player.pause();
  const fps=episodes[index].clips[engine].fps;
  const target=(Math.floor(player.currentTime*fps+1e-5)+direction+.001)/fps;
  player.currentTime=Math.max(0,Math.min(player.duration-.5/fps,target));
}
$("back").onclick=()=>step(-1);
$("forward").onclick=()=>step(1);
$("is").onclick=()=>select(index,"isaac",true);
$("mj").onclick=()=>select(index,"mujoco",true);
$("prev").onclick=()=>select(index-1,engine,true);
$("next").onclick=()=>select(index+1,engine,true);
$("only").onchange=highlight;
$("loop").onclick=()=>{
  player.loop=!player.loop;
  $("loop").setAttribute("aria-pressed", String(player.loop));
};
document.querySelectorAll("[data-rate]").forEach(b=>b.onclick=()=>{
  rate=Number(b.dataset.rate);
  player.defaultPlaybackRate=player.playbackRate=rate;
  document.querySelectorAll("[data-rate]").forEach(node=>node.setAttribute("aria-pressed",String(node===b)));
});
document.querySelectorAll(".jump").forEach(b=>b.onclick=()=>{
  select(Number(b.dataset.index),engine,true);
  $("replays").scrollIntoView({block:"start"});
  buttons[index].focus({preventScroll:true});
});
window.addEventListener("keydown",e=>{
  if(e.defaultPrevented||e.ctrlKey||e.altKey||e.metaKey||e.target.closest("video,input,.scroll")) return;
  if(e.key==="ArrowLeft"||e.key==="ArrowRight"){
    e.preventDefault();
    select(index+(e.key==="ArrowLeft"?-1:1),engine,true);
  }else if(e.key===" "&&!e.target.closest("button,a")&&!player.hidden){
    e.preventDefault();
    if(player.paused) player.play().catch(()=>{}); else player.pause();
  }
});
select(0,"isaac",false);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--standalone", action="store_true", help="Also embed MP4, JPG, and CSV into a single HTML")
    args = parser.parse_args()
    try:
        print(build(args.results, args.standalone))
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
