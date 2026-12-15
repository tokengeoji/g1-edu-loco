# Author: Codex (IIC)
"""Seeded actor-observation and stereo-filter experiments for the parallel Isaac scene."""
import hashlib
import os

import torch
import torch.nn.functional as F


def stereo_profile():
    profile = os.environ.get("G1_STAIR_STEREO_FILTER", "legacy")
    if profile not in ("legacy", "masked-blur-v1", "subpixel-v1"):
        raise ValueError(f"Unknown stereo profile {profile!r}")
    return profile


def matching_right_depth(right_rows, right_coordinate):
    # Coordinates are measured from the image boundary. Array element i is centered at i+0.5.
    center = torch.nan_to_num(right_coordinate - .5, nan=-2., posinf=-2., neginf=-2.)
    lo = center.floor().long()
    hi = lo + 1
    last = right_rows.shape[2] - 1
    a = right_rows.gather(2, lo.clamp(0, last))
    b = right_rows.gather(2, hi.clamp(0, last))
    nearest = torch.where(center - lo < .5, a, b)
    smooth = (lo >= 0) & (hi <= last) & torch.isfinite(a) & torch.isfinite(b) & ((a-b).abs() <= .012)
    return torch.where(smooth, torch.lerp(a, b, center-lo), nearest)


def masked_blur(crop, far, kernel):
    # Normalize the same release Gaussian kernel over observed samples only.
    valid = torch.isfinite(crop)
    pairs = torch.stack((crop.nan_to_num().clamp(0., far), valid.to(crop.dtype)), 1).double()
    blurred = F.conv2d(F.pad(pairs, (1,1,1,1), mode="reflect"),
                       torch.outer(kernel, kernel).expand(2,1,3,3).contiguous(), groups=2)
    weight = blurred[:,1]
    return torch.where(weight > 0, blurred[:,0] / weight.clamp_min(1.e-12), far)


class ActorSensorTrial:
    def __init__(self, device, stage, seed, rollout):
        modes = {"sequential", "clean", "train", "noisy-eval", "train-and-noisy-eval"}
        mode = os.environ.get("G1_STAIR_OBS_NOISE", "clean")
        if mode not in modes:
            raise ValueError(f"Unknown observation noise setting {mode!r}")
        self.proprio_only = mode == "sequential"
        self.enabled = mode == "train-and-noisy-eval" or (stage == "train" and mode == "train") or (
            stage == "eval" and mode == "noisy-eval")
        self.seed = int.from_bytes(hashlib.sha256(f"stair-sensors-v1/{stage}/{seed}/{rollout}".encode()).digest()[:8], "big")
        self.rng = torch.Generator(device=device).manual_seed(self.seed)
        self.spec = dict(profile="actor-sensor-v1" if self.enabled else "clean", seed=self.seed,
                         stereo_filter=stereo_profile(), stage=stage)
        if self.proprio_only:
            self.spec.update(profile="imu-joint-velocity", proprio_uniform_halfwidth=[.2,.05,0.,.5])
        if self.enabled:
            self.spec.update(proprio_uniform_halfwidth=[.2,.05,.01,.5], frame_delay_exposures=[0,1],
                             axial_noise_std_m_per_m2=.002, dropout_fraction=.01,
                             scope="actor observations; entry gate uses native stereo")

    def uniform(self, reference):
        return torch.rand(reference.shape, dtype=reference.dtype, device=reference.device, generator=self.rng)

    def body(self, angular, gravity, q, dq):
        signals = (angular, gravity, q, dq)
        if self.proprio_only:
            return (angular + (2*self.uniform(angular)-1)*.2, gravity + (2*self.uniform(gravity)-1)*.05,
                    q, dq + (2*self.uniform(dq)-1)*.5)
        if not self.enabled:
            return signals
        return tuple(signal + (2*self.uniform(signal)-1)*width for signal, width in zip(signals, (.2,.05,.01,.5)))

    def depth(self, axial):
        if not self.enabled:
            return axial
        noise = torch.randn(axial.shape, dtype=axial.dtype, device=axial.device, generator=self.rng)
        noisy = axial + .002 * axial.square() * noise
        return noisy.masked_fill(self.uniform(axial) < .01, torch.nan)
