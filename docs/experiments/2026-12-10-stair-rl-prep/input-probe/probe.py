# Author: Codex (IIC)
"""Evaluate the frozen ONNX actor with recorded body and depth histories in a paired 2 x 2 design."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from simulation.policy.prepare import DEFAULT_MODEL
from simulation.policy.rollout import JOINTS, StairPolicy


def examples(episode, contact):
    with np.load(episode / "policy_steps.npz") as p, np.load(episode / "physics_steps.npz") as dynamics:
        times = p["time_s"]
        assert str(p["run_id"]) == episode.name
        last = dynamics["time_post_s"][dynamics["accepted"]][-1]
        xs = []
        for event, t in (("reset", 0.), ("riser_minus_160ms", contact-.16),
                         ("riser", contact), ("riser_plus_120ms", contact+.12)):
            if t > last + 1e-9 or t < 0.:
                xs.append((event, None))
                continue
            i = np.searchsorted(times, t + 1e-9, "right") - 1
            assert i >= 0 and abs(t-times[i]) <= .020000001
            xs.append((event, (i, times[i], p["body_history"][i].copy(), p["embedding"][i].copy(), p["action"][i].copy())))
    return dict(xs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    episode_table = ROOT / "docs/experiments/2026-12-09-hiking-reproduction/terminal-events.csv"
    contact = {r["run_id"]:float(r["first_loaded_riser_side_s"]) for r in csv.DictReader(episode_table.open())}
    actor = StairPolicy(args.model).actor
    port = actor.get_inputs()[0].name
    def predict(b, e):
        return actor.run(None, {port:np.concatenate((b,e))[None]})[0][0]

    rows = []
    for seed in range(1000,1010):
        reference = f"M1-h050-s{seed}"
        a = examples(args.matrix / "M1" / reference, contact[reference])
        for height in (75,150):
            variant = f"M1-h{height:03}-s{seed}"
            b = examples(args.matrix / "M1" / variant, contact[variant])
            for event in a:
                row = dict(reference=reference, variant=variant, event=event)
                if a[event] is None or b[event] is None:
                    rows.append(dict(row, status="OUTSIDE_ACCEPTED_TRAJECTORY"))
                    continue
                ia,ta,ba,ea,aa = a[event]
                ib,tb,bb,eb,ab = b[event]
                y00,y01,y10,y11 = predict(ba,ea), predict(ba,eb), predict(bb,ea), predict(bb,eb)
                assert np.array_equal(y00,aa) and np.array_equal(y11,ab)
                d_depth = (y01-y00 + (y11-y10))/2
                d_body = (y10-y00 + (y11-y01))/2
                delta = y11-y00
                np.testing.assert_allclose(d_body+d_depth,delta,atol=1e-6,rtol=1e-6)
                if event == "reset":
                    assert np.array_equal(ba,bb)
                axis = int(np.argmax(np.abs(delta)))
                rms = lambda x: float(np.linalg.norm(x.astype(float))/np.sqrt(len(x)))
                rows.append(dict(row, status="EVALUATED", reference_inference_id=ia, variant_inference_id=ib,
                                 reference_sim_s=ta, variant_sim_s=tb, depth_effect_rms=rms(d_depth),
                                 body_effect_rms=rms(d_body), interaction_rms=rms((y11-y10)-(y01-y00)),
                                 observed_delta_rms=rms(delta), max_delta_joint=JOINTS[axis],
                                 max_delta_joint_signed_action_diff=float(delta[axis]),
                                 same_joint_depth_effect=float(d_depth[axis]), same_joint_body_effect=float(d_body[axis])))
    with args.output.open("x", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=next(r.keys() for r in rows if r["status"]=="EVALUATED"),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
