"""Reconcile Adam counters and paired support records across saved boundaries."""
import collections
import hashlib
import json
from pathlib import Path
import sys

import torch


def check(ok, what):
    if not ok:
        raise ValueError(what)


def initial(pt):
    m = json.loads(pt.with_suffix(".json").read_text())
    check(m["update"] == 0 and m["checkpoint_sha256"] == hashlib.sha256(pt.read_bytes()).hexdigest(),
          "initial checkpoint")
    opt = torch.load(pt, map_location="cpu", weights_only=True, mmap=True)["optimizer"]
    groups = {}
    for group in opt["param_groups"]:
        slots = [opt["state"][i] for i in group["params"] if i in opt["state"]]
        steps = {int(s["step"]) for s in slots}
        check(len(steps) <= 1 and len(slots) in (0,len(group["params"])), "initial Adam")
        groups[group["role"]] = dict(slots=len(slots),step=next(iter(steps),0))
    return dict(sha256=m["checkpoint_sha256"], actor=m["actor_hash"], scale=m["log_std_hash"],
                critic=m.get("critic_hash"), groups=groups)


def compare(folder):
    strict = {r["id"]:r for r in map(json.loads,(folder/"details.jsonl").read_text().splitlines())}
    out = {d:collections.Counter(episodes=0,level_changes=0,tick_changes=0,ticks=0) for d in ("UP","DOWN")}
    for row in map(json.loads,(folder/"trials.jsonl").read_text().splitlines()):
        x = strict.pop(row["id"])
        check(row["di"] == x["di"] and len(x["ticks"]) == x["level"]
              and len(row["passed"]) == row["level"], "trial linkage")
        a = out[row["di"]]
        a["episodes"] += 1
        a["level_changes"] += int(x["level"] != row["level"])
        for t, tick in zip(row["passed"],x["ticks"]):
            a["ticks"] += 1
            a["tick_changes"] += int(round(t*row["hz"]) != tick)
    check(not strict and all(a["episodes"] == 100 for a in out.values()), "trial count")
    return out


def audit(gpu, end):
    initial = json.loads(Path(f"audit/gpu{gpu}_initial_adam.json").read_text())
    steps = {k:v["step"] for k,v in initial["groups"].items()}
    results = []
    frozen = []
    previous = (initial["actor"], initial["scale"])
    for u in range(50, end+1, 50):
        folder, = [d for d in (base/f"gpu{gpu}_u{u}" for base in (Path("boundary"),Path("prior/checkpoints")))
                   if d.is_dir()]
        source = folder / f"after{gpu}"
        for i in range(u-49,u+1):
            m = json.loads((source/f"update-{i:06d}.json").read_text())
            check(m["update"] == i and m["optimizer_steps"] > 0, "PPO index")
            current = (m["actor_hash"],m["log_std_hash"])
            hold = m["actor_unchanged"]
            check(hold == m["log_std_unchanged"] == (previous[0] == current[0])
                  == (previous[1] == current[1]), "parameter history")
            previous = current
            steps["critic"] += m["optimizer_steps"]
            if hold:
                check(m["frozen_adam_unchanged"], "Adam on frozen step")
                frozen.append(i)
            else:
                for key in ("actor_encoder","log_std"):
                    steps[key] += m["optimizer_steps"]
        pt = source/f"update-{u:06d}.pt"
        check(hashlib.sha256(pt.read_bytes()).hexdigest() == m["checkpoint_sha256"], "hash")
        opt = torch.load(pt, map_location="cpu", weights_only=True, mmap=True)["optimizer"]
        observed = {}
        for group in opt["param_groups"]:
            ids = group["params"]
            value, = {int(opt["state"][i]["step"]) for i in ids}
            observed[group["role"]] = value
        check(observed == steps and len(opt["state"]) == 23, "Adam counters")
        results.append(dict(update=u, steps=observed, local_support=compare(folder)))
    return dict(gpu=gpu, initial=initial, frozen_updates=frozen, boundaries=results)


if __name__ == "__main__":
    result = initial(Path(sys.argv[1])) if len(sys.argv) == 2 else audit(*map(int,sys.argv[1:]))
    print(json.dumps(result, indent=2, allow_nan=False))
