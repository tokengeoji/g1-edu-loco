"""Use a single physical reset render per seed across frozen checkpoints, after verifying camera poses."""
from hashlib import file_digest
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

IMAGE_FIELDS = ("raw_axial_m", "left_axial_m", "right_axial_m", "valid_pixels")
POSE_FIELDS = ("torso_pose", "dense_intrinsics", "scene_pose_readback_w")

def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

def frozen_camera(base):
    class FrozenResetCamera(base):
        served = False

        def read(self, sim, torso_pose):
            axial, meta = super().read(sim, torso_pose)
            if self.served:
                return axial, meta
            self.served = True
            folder = Path(os.environ["G1_MATCHED_RESET_FOLDER"])
            label = os.environ["G1_MATCHED_ARM"]
            folder.mkdir(parents=True, exist_ok=True)
            live = {"raw_axial_m": axial.cpu().numpy(), "torso_pose": torso_pose.cpu().numpy()}
            for name in (*IMAGE_FIELDS[1:], *POSE_FIELDS[1:]):
                live[name] = meta[name].cpu().numpy()
            saved = folder / f"{label}-native-reset.npz"
            if saved.exists():
                saved = folder / f"{label}-native-reset-{time.time_ns()}.npz"
            with saved.open("xb") as out:
                np.savez_compressed(out, **live)
            canonical = folder / "common-reset.npz"
            if label == "parent311" and not canonical.exists():
                os.link(saved, canonical)
            with np.load(canonical, allow_pickle=False) as ref:
                for name in POSE_FIELDS:
                    np.testing.assert_array_equal(live[name], ref[name])
                same = {name: int(np.sum([
                    a.tobytes() == b.tobytes() for a, b in zip(live[name], ref[name], strict=True)
                ])) for name in IMAGE_FIELDS}
                if any(value != self.num_envs for value in same.values()):
                    axial = torch.as_tensor(ref["raw_axial_m"], device=self.device)
                    for name in IMAGE_FIELDS[1:]:
                        meta[name] = torch.as_tensor(ref[name], device=self.device)
            (folder / f"{label}-reset.json").write_text(json.dumps({
                "native_path": str(saved), "native_sha256": digest(saved), "canonical_path": str(canonical),
                "canonical_sha256": digest(canonical), "native_bit_identical_lanes": same,
                "trials": self.num_envs, "matching_pose_and_intrinsics_lanes": self.num_envs,
                "canonical_tick": 0, "all_later_frames": "native trajectory-conditioned stereo render",
            }, indent=2) + "\n")
            return axial, meta
    return FrozenResetCamera
