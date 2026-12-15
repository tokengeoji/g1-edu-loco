# Author: Codex (IIC)
"""Summarize completed stage-three updates and independently checked strict panels."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from render_report import render

HERE = Path(__file__).resolve().parent
KINDS = ("all", "up", "down", "continuous")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def summarize_lanes(rows):
    result = {}
    for kind in KINDS:
        group = [l for l in rows if kind == "all" or l["course"] == kind]
        if not group:
            continue
        result[kind] = dict(n=len(group), first_tread=sum(l["first_tread"] for l in group),
                            departure_lip=sum(l["departure_lip"] for l in group),
                            collisions=sum(l["first_tread"] or l["departure_lip"] for l in group),
                            step40=mean(l["legacy_levels"] for l in group), step150=mean(l["reached"] for l in group),
                            first_stable=sum(l["reached"] > 0 for l in group), safe=sum(l["safe"] for l in group),
                            lateral_mae_m=mean(l["lateral_mae_m"] for l in group),
                            yaw_mae_deg=mean(l["yaw_mae_deg"] for l in group),
                            outcomes=dict(Counter(l["outcome"] for l in group)))
    return result


def depth_check(run, index, baseline_root):
    raw = run / f"fixed-inputs-{index:06}.npz"
    with np.load(raw, allow_pickle=False) as a:
        first = a["episode_tick"] == 0
        slots = a["slot"][first]
        hashes = {int(s): hashlib.sha256(frame.tobytes()).digest() for s, frame in zip(slots, a["depth_history"][first])}
    q, = (baseline_root / "public/partial-traces/all-rollouts").glob("*/receipt.json")
    receipt = json.loads(q.read_text())
    with np.load(q.parent / receipt["dataset"]["path"], allow_pickle=False) as data:
        zero = data["action_episode_tick"] == 0
        assert zero.sum() == len(hashes) == 75
        return sum(hashes[int(s)] == h.tobytes() for s, h in zip(data["action_slot"][zero], data["action_depth_history_sha256"][zero]))


def read_panel(run, panel, index, rows_expected):
    path = run / f"{panel}-{index:06}.json"
    x = json.loads(path.read_text())
    assert x["update"] == index and x["checkpoint_sha256"] == digest(run / f"update-{index:06}.pt")
    assert len(x["lanes"]) == rows_expected
    if panel == "fixed":
        assert x["policy_inputs_sha256"] == digest(run / f"fixed-inputs-{index:06}.npz")
    assert all(bool(l["safe"]) == (l["outcome"] == "complete") for l in x["lanes"])
    return x


def summarize(run, index, baseline_root, output):
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["num_envs"] == 75 and manifest["critic_warmup"] == 20 and manifest["official_anchor_coef"] == .02
    base = json.loads((HERE / "baselines.json").read_text())
    updates = []
    for u in range(1, index + 1):
        x = json.loads((run / f"update-{u:06}.json").read_text())
        assert u == x["update"] and x["critic_only"] == (u <= 20) and len(x["lanes"]) == 75
        assert x["before"]["critic"] != x["after"]["critic"]
        if u <= 20:
            assert x["before"]["actor"] == x["after"]["actor"] and x["before"]["log_std"] == x["after"]["log_std"]
        if updates:
            assert prev == x["before"]
        prev = x["after"]
        cols = ("update", "stage", "transitions", "value_loss", "value_explained_variance", "critic_only",
                "policy_loss", "official_anchor_loss", "official_anchor_coef", "official_anchor_to_abs_policy_loss",
                "official_anchor_to_policy_abs", "post_update_exact_kl", "optimizer_steps", "discarded_rollouts")
        updates.append({k:x[k] for k in cols})
    period = []
    for lo, hi in ((1,5), (16,20), (21,30), (31,40), (41,50), (51,75), (76,100)):
        if hi > index:
            continue
        group = updates[lo-1:hi]
        def stats(key):
            v = [u[key] for u in group if u[key] is not None]
            return dict(median=median(v), mean=mean(v), min=min(v), max=max(v)) if v else None
        period.append(dict(first=lo, last=hi, value_loss=stats("value_loss"), explained_variance=stats("value_explained_variance"),
                           anchor_ratio=stats("official_anchor_to_abs_policy_loss"), anchor_ratio_unsigned=stats("official_anchor_to_policy_abs"),
                           kl=stats("post_update_exact_kl")))
    panels, promotions = {}, []
    stage = streak = 0
    heights = (5., 6.5, 10., 15., 20.)
    for u in range(25, index + 1, 25):
        x = read_panel(run, "promotion", u, 75)
        assert stage == x["stage"]
        qualified = all(m["first_step_rate"] >= .8 and m["fraction_steps"] >= .65 and m["safe_rate"] >= .4
                        for m in x["by_course"].values())
        streak = streak + 1 if qualified else 0
        if streak >= 2 and stage < 4:
            stage, streak = stage+1, 0
        promotions.append(dict(update=u, qualified=qualified, next_height_cm=heights[stage], streak=streak,
                               by_course=x["by_course"]))
        if u % 50 == 0:
            fixed = read_panel(run, "fixed", u, 75)
            long = read_panel(run, "long", u, 50)
            assert len({(l["course"], l["rise"], l["going"]) for l in fixed["lanes"]}) == 75
            assert len({(l["course"], l["rise"], l["going"]) for l in long["lanes"] if l["steps"] == 10}) == 50
            panels[u] = dict(fixed=summarize_lanes(fixed["lanes"]), fixed_5cm=summarize_lanes([l for l in fixed["lanes"] if l["rise"]==.05]),
                             height_panel=summarize_lanes(x["lanes"]), stage_height_cm=heights[x["stage"]],
                             long=summarize_lanes(long["lanes"]), match_reset_depth=depth_check(run,u,baseline_root))
    totals = [u["transitions"] for u in updates]
    result = dict(manifest=manifest, updates=index, transitions=sum(totals), per_update=dict(min=min(totals), max=max(totals), mean=mean(totals)),
                  checkpoints={u:digest(run / f"update-{u:06}.pt") for u in (20,25,50,75,100) if u <= index},
                  selected_updates=[u for u in updates if u["update"] in (1,5,10,15,20,21,25,50,75,100)],
                  periods=period, promotion=promotions, panels=panels, baselines={k:summarize_lanes(v["lanes"]) for k,v in base.items()})
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"updates-{index}.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(updates[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(updates)
    (output / f"report-{index}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    render(output, index)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("index", type=int, choices=(50,100))
    p.add_argument("output", type=Path)
    p.add_argument("--baseline-root", type=Path, default=Path("/workspace/runs/g1-stable-step-phase1"))
    args=p.parse_args()
    summarize(args.run,args.index,args.baseline_root,args.output)
