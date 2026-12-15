"""Check one accepted native PPO update against its preceding checkpoint and raw progress log."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

import torch


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def locate(root, index):
    training = root / "training"
    pins = [root / "optimizer-migration-v2" / f"checkpoint-{index}.pt"]
    pins.extend(sorted((training / "trace-checkpoints").glob("*.pt")))
    pins.extend(sorted((root / "drive-outbox").glob("*.pt")))
    pins.extend(sorted((training / "rolling").glob("checkpoint-*.pt")))
    for pin in pins:
        if pin.is_file():
            payload = torch.load(pin, weights_only=True, map_location="cpu")
            if payload["progress"]["ppo_updates"] == index:
                return pin, digest(pin), payload
    raise FileNotFoundError(f"PPO {index} was not found in {root}")


def measure(scope, name, before, after, groups):
    delta = after - before
    g = groups[scope]
    g["tensors"] += 1
    g["changed_tensors"] += int(bool(delta.any()))
    g["elements"] += delta.numel()
    g["changed_elements"] += torch.count_nonzero(delta).item()
    g["maximum_abs_delta"] = max(g["maximum_abs_delta"], float(delta.abs().max()))


def pin_sample(path, sha256, folder):
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / (sha256 + ".pt")
    try:
        destination.hardlink_to(path)
    except FileExistsError:
        pass
    if digest(destination) != sha256:
        raise ValueError("Published sample changed during capture")
    return destination


def transition(root, update, pin_dir=None):
    torch.set_num_threads(1)
    before_path, before_hash, before = locate(root, update - 1)
    after_path, after_hash, after = locate(root, update)
    if pin_dir is not None:
        before_path = pin_sample(before_path, before_hash, pin_dir / root.name)
        after_path = pin_sample(after_path, after_hash, pin_dir / root.name)
    if before["progress"]["ppo_updates"] + 1 != after["progress"]["ppo_updates"]:
        raise ValueError("Update pair is not consecutive")
    log = root / "training" / "progress.jsonl"
    # Keep the non-rotated and immediately preceding native logs in the search.
    candidates = [log.with_name("progress.previous.jsonl"), log]
    events = [json.loads(line) for path in candidates if path.is_file() for line in path.read_text().splitlines()]
    ppo, = [e for e in events if e.get("event") == "ppo_update" and e.get("ppo_updates") == update]
    if after["progress"]["optimizer_steps"] - before["progress"]["optimizer_steps"] != ppo["optimizer_steps_this_update"]:
        raise ValueError("Native step count and saved Adam state disagree")
    groups = defaultdict(lambda: dict(tensors=0, changed_tensors=0, elements=0, changed_elements=0, maximum_abs_delta=0))
    for key in ("mean_policy", "critic", "log_std"):
        if key == "log_std":
            measure("log_std", key, before[key], after[key], groups)
            continue
        for name, previous in before[key].items():
            current = after[key][name]
            category = name.split(".", 1)[0] if key == "mean_policy" else key
            if previous.shape != current.shape:
                if (key, name, tuple(previous.shape), tuple(current.shape)) != ("critic", "0.weight", (256, 776), (256, 778)):
                    raise ValueError(f"Unexpected migration for {name}: {previous.shape} -> {current.shape}")
                new = current[:, 776:]
                measure("new_critic_columns_from_zero", name, torch.zeros_like(new), new, groups)
                current = current[:, :776]
            measure(category, name, previous, current, groups)
    adam = []
    for ga, gb in zip(before["optimizer"]["param_groups"], after["optimizer"]["param_groups"], strict=True):
        if ga["params"] != gb["params"]:
            raise ValueError("Adam parameter order changed")
        steps = set()
        for p in ga["params"]:
            a = before["optimizer"]["state"][p]
            b = after["optimizer"]["state"][p]
            steps.add(int(b["step"]) - int(a["step"]))
        adam.append(dict(role=ga["role"], parameters=len(ga["params"]), step_increases=sorted(steps),
                         previous_lr=ga["lr"], saved_lr=gb["lr"]))
    keys = ("optimizer_steps_this_update", "optimizer_schedule", "post_update_exact_kl", "critic_only",
            "learning_rate", "next_learning_rate", "accepted_log_std_lr", "next_log_std_lr",
            "mean_std_before", "mean_std_after", "mean_slot_return", "episode_outcomes", "transitions")
    return dict(run=root.name, ppo_update=update, before_path=str(before_path), before_sha256=before_hash,
                after_path=str(after_path), after_sha256=after_hash, after_bytes=after_path.stat().st_size,
                new_transitions=after["progress"]["transitions"] - before["progress"]["transitions"],
                scale_shape=list(after["log_std"].shape), actual_tensors=dict(groups), adam=adam,
                native_ppo={k:ppo.get(k) for k in keys}, native_progress=str(log),
                optimizer_origin=after["progress"]["optimizer_parent_sha256"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("update", type=int)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pin-dir", type=Path, help="Keep hardlinked, content-addressed copies outside the trainer")
    args = ap.parse_args()
    output = json.dumps(transition(args.run.resolve(), args.update, args.pin_dir), indent=2) + "\n"
    if args.out:
        args.out.write_text(output)
    else:
        print(output, end="")
