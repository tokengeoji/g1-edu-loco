"""Read the saved Adam scale group without restoring a training process."""
import hashlib
import json
import sys
from pathlib import Path


def extract(folder, start, end):
    import torch

    for u in range(start, end+1):
        path = folder / f"update-{u:06d}.pt"
        meta = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as f:
            sha = hashlib.sha256()
            for data in iter(lambda: f.read(1024*1024), b""):
                sha.update(data)
            digest = sha.hexdigest()
        if digest != meta["checkpoint_sha256"] or meta["update"] != u:
            raise ValueError(f"checkpoint identity at {u}")
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        opt = ck["optimizer"]
        group, = [g for g in opt["param_groups"] if g["role"] == "log_std"]
        slot, = group["params"]
        state = opt["state"][slot]
        policy = opt["param_groups"][0]
        if (policy["schedule"] != "official-split-adaptive-v3" or policy["warmup_remaining"]
                or group["weight_decay"] or group["maximize"] or group["amsgrad"]
                or tuple(group["betas"]) != (.9, .999) or torch.cuda.is_initialized()):
            raise ValueError(f"unexpected optimizer at {u}")
        tensors = (ck["log_std"], state["exp_avg"], state["exp_avg_sq"])
        if any(t.shape != (29,) or t.dtype != torch.float32 for t in tensors):
            raise ValueError(f"scale shape or dtype at {u}")
        yield dict(update=u, sha256=digest, step=int(state["step"]), scale=tensors[0].tolist(),
                   m=tensors[1].tolist(), v=tensors[2].tolist())


if __name__ == "__main__":
    for record in extract(Path.cwd(), *map(int, sys.argv[1:])):
        print(json.dumps(record, allow_nan=False, separators=(",", ":")))
