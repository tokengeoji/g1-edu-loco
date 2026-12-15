# Author: Codex (IIC)
"""Load measured, ordered-support prefixes for supervised rehearsal of the stair actor."""
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import torch

from simulation.isaaclab.stair_course import GAIT_RULE_ID

REHEARSAL_ROWS = 96
SUPPORT_LEAD_S = .2


def _verified_path(root, relative, digest):
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Partial trace points outside its archive")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Partial trace checksum mismatch: {path}")
    return path


def _observation_hash(body, depth):
    result = sha256(body.tobytes())
    result.update(depth.tobytes())
    return result.digest()


def _select_prefix_rows(starts, cutoff, receipt):
    """Keep full-trajectory coverage and rehearse actions leading to measured supports."""
    rows = np.arange(len(starts))
    near_support = np.zeros(len(rows), dtype=bool)
    lead_ticks = round(SUPPORT_LEAD_S / receipt["physics_dt_s"])
    for event in receipt.get("ordered_support_events", []):
        tick = event["tick"]
        if tick <= cutoff:
            near_support |= (starts >= tick - lead_ticks) & (starts < tick)

    def spread(indices, count):
        return indices[np.linspace(0, len(indices) - 1, min(count, len(indices)), dtype=np.intp)]

    if len(rows) <= REHEARSAL_ROWS or not near_support.any():
        return spread(rows, REHEARSAL_ROWS), near_support
    baseline = spread(rows, REHEARSAL_ROWS // 2)
    remaining = np.setdiff1d(rows, baseline, assume_unique=True)
    targeted = spread(remaining[near_support[remaining]], REHEARSAL_ROWS - len(baseline))
    remaining = np.setdiff1d(remaining, targeted, assume_unique=True)
    fill = spread(remaining, REHEARSAL_ROWS - len(baseline) - len(targeted))
    return np.sort(np.concatenate((baseline, targeted, fill))), near_support


def read_partial_rehearsal(directory, holdout):
    """Select one measured prefix per course and height, ending at its last ordered support."""
    if directory is None or not (directory / "best.json").is_file():
        return None, []
    root = Path(directory).resolve()
    candidates = {}
    for item in json.loads((root / "best.json").read_text())["conditions"].values():
        path = _verified_path(root, item["receipt_path"], item["receipt_sha256"])
        receipt = json.loads(path.read_text())
        prefix = receipt.get("positive_prefix")
        if not prefix or receipt["gait_rule_id"] != GAIT_RULE_ID:
            continue
        levels = int(receipt["ascent_levels"]) + int(receipt["descent_levels"])
        crossed = receipt["support"].get("upper_crossed_s")
        crossed_before_cut = crossed is not None and round(crossed / receipt["physics_dt_s"]) <= prefix["end_accepted_tick"]
        going = receipt["course_geometry"]["geometry"]["going_m"]
        key = receipt["course"], receipt["rise_m"], going
        score = (receipt["complete"], levels, crossed_before_cut,
                 "deterministic" in receipt["policy_mode"] or "mean" in receipt["policy_mode"])
        if levels > 0 and (key not in candidates or score > candidates[key][0]):
            candidates[key] = score, path, item, receipt

    held = {_observation_hash(b, d) for b, d in zip(holdout[0].detach().cpu().numpy(),
                                                   holdout[1].detach().cpu().numpy())}
    batches, sources = [], []
    for _, path, item, receipt in candidates.values():
        prefix = receipt["positive_prefix"]
        data = _verified_path(path.parent, prefix["path"], prefix["sha256"])
        with np.load(data, allow_pickle=False) as archive:
            starts, ends = archive["episode_tick"], archive["accepted_tick"]
            cutoff = int(prefix["end_accepted_tick"])
            if (not len(starts) or len(starts) != prefix["rows"] or len(ends) != len(starts)
                    or cutoff != ends[-1] or np.any(ends <= starts) or np.any(ends > cutoff)
                    or np.any(np.diff(starts) <= 0)):
                raise ValueError(f"Partial prefix exceeds its last measured support: {data}")
            selected, near_support = _select_prefix_rows(starts, cutoff, receipt)
            tensors = [archive[name][selected] for name in ("body_history", "depth_history", "raw_action")]
            for array, shape in zip(tensors, [(768,), (8, 18, 32), (29,)]):
                if array.shape[1:] != shape or not np.isfinite(array).all():
                    raise ValueError(f"Invalid observation or raw action in {data}")
            keep = [i for i, (b, d) in enumerate(zip(*tensors[:2])) if _observation_hash(b, d) not in held]
            if keep:
                batches.append([torch.tensor(a[keep], dtype=torch.float32) for a in tensors])
                sources.append(dict(course=receipt["course"], rise_m=receipt["rise_m"],
                                    going_m=receipt["course_geometry"]["geometry"]["going_m"], rows=len(keep),
                                    support_lead_s=SUPPORT_LEAD_S, support_lead_rows=int(near_support[selected[keep]].sum()),
                                    policy_mode=receipt["policy_mode"], receipt=str(path),
                                    receipt_sha256=item["receipt_sha256"], prefix_sha256=prefix["sha256"],
                                    end_accepted_tick=cutoff))
    return (tuple(map(torch.cat, zip(*batches))) if batches else None), sources
