# Author: Codex (IIC)
"""Recompute PPO action likelihoods on real, previously stored stochastic SIM draws, without updates."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch


def inspect(path, session):
    with np.load(path / "exploration.npz") as e, np.load(path / "policy_steps.npz") as p, np.load(path / "commands.npz") as c:
        sigma = float(e["sigma"])
        if sigma <= 0:
            raise ValueError("A deterministic episode has no Gaussian action likelihood")
        sampled, mean = e["sampled_raw"], e["mean"]
        np.testing.assert_array_equal(sampled, p["action"])
        np.testing.assert_array_equal(p["previous_action"][1:], sampled[:-1])
        np.testing.assert_array_equal(sampled, mean + np.float32(sigma) * e["epsilon"])
        rerun = session.run(["raw_action"], {"body_history":p["body_history"], "depth_history":p["encoder_input"]})[0]
        np.testing.assert_allclose(rerun, mean, rtol=0., atol=1e-5)
        distribution = torch.distributions.Independent(torch.distributions.Normal(
            torch.from_numpy(mean).double(), sigma), 1)
        old_logp = e["old_log_prob_raw"]
        replay_logp = distribution.log_prob(torch.from_numpy(sampled).double()).numpy()
        np.testing.assert_allclose(replay_logp, old_logp, rtol=0, atol=1e-10)
        ratio = np.exp(replay_logp - old_logp)
        mapped = (c["q_default_policy_rad"] + c["action_scale"] * sampled) * c["signs"]
        np.testing.assert_allclose(mapped, c["mapped_target_rad"], rtol=0, atol=1e-10)
        # A diagnostic misuse: invert the post-limit target and score it as the sampled action.
        reconstructed = (c["signs"] * c["applied_target_rad"] - c["q_default_policy_rad"]) / c["action_scale"]
        clipped = (c["position_clip_mask"] | c["rate_clip_mask"]).any(axis=1)
        error = abs(distribution.log_prob(torch.from_numpy(reconstructed)).numpy() - old_logp)
        return dict(run_id=path.name, raw_sigma=sigma, policy_calls=len(sampled),
                    mean_replay_max_abs=float(abs(rerun-mean).max()), clip_calls=int(clipped.sum()),
                    ratio_unchanged_policy_max_abs_error=float(abs(ratio - 1).max()),
                    stored_logp_max_abs_error=float(abs(replay_logp-old_logp).max()),
                    clipped_inverse_logp_median_abs_error=float(np.median(error[clipped])) if clipped.any() else None,
                    clipped_inverse_logp_max_abs_error=float(error[clipped].max()) if clipped.any() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stochastic_traces", type=Path)
    parser.add_argument("combined_onnx", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(a.combined_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    plan = json.loads((a.stochastic_traces / "plan.json").read_text())
    paths = [a.stochastic_traces / f"S{round(100*sigma):02d}-seed{r['spawn_seed']}"
             for sigma in plan["sigmas"] if sigma > 0 for r in plan["runs"]]
    if not paths:
        raise ValueError("No registered stochastic rollouts")
    rows = [inspect(path, session) for path in paths]
    with a.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"episodes":len(rows), "calls":sum(r["policy_calls"] for r in rows),
                      "clipped_calls":sum(r["clip_calls"] for r in rows),
                      "max_ratio_error":max(r["ratio_unchanged_policy_max_abs_error"] for r in rows)}))


if __name__ == "__main__":
    main()
