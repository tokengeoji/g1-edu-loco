# Author: Codex (IIC)
"""Timestamp the two CPU ONNX calls on every archived lab input and check output identity."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from simulation.policy.rollout import StairPolicy
from simulation.policy.prepare import DEFAULT_MODEL, FILES


def describe(intervals_ns):
    us = intervals_ns / 1000.
    return dict(n=len(us), min_us=float(us.min()), median_us=float(np.median(us)), p95_us=float(np.percentile(us, 95)),
                p99_us=float(np.percentile(us, 99)), max_us=float(us.max()), exceeding_20ms=int((us > 20000).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    episodes = sorted(path.parent for path in args.matrix.glob("M*/M*/policy_steps.npz"))
    if not episodes:
        parser.error("No recorded policy steps")
    args.output.mkdir(parents=True)
    policy = StairPolicy(DEFAULT_MODEL)
    enc_name = policy.encoder.get_inputs()[0].name
    act_name = policy.actor.get_inputs()[0].name
    runs = []
    intervals = []
    wall_start = time.time_ns()
    for episode in episodes:
        with np.load(episode / "policy_steps.npz", allow_pickle=False) as data:
            frames, body = data["encoder_input"], data["body_history"]
            latents, inputs, actions = data["embedding"], data["actor_input"], data["action"]
            sim_time, ids = data["time_s"], data["inference_id"]
            if str(data["run_id"]) != episode.name or not np.array_equal(ids, np.arange(len(sim_time))):
                raise ValueError(f"Invalid input IDs in {episode}")
        stamps = np.empty((len(ids), 4), np.int64)
        for i in range(len(ids)):
            feed = {enc_name: frames[i:i+1]}
            start = time.perf_counter_ns()
            emb = policy.encoder.run(None, feed)[0]
            after_encoder = time.perf_counter_ns()
            actor_input = np.concatenate((body[i:i+1], emb), axis=1)
            actor_feed = {act_name: actor_input}
            before_actor = time.perf_counter_ns()
            action = policy.actor.run(None, actor_feed)[0]
            end = time.perf_counter_ns()
            stamps[i] = start, after_encoder, before_actor, end
            if not (np.array_equal(emb[0], latents[i]) and np.array_equal(actor_input[0], inputs[i])
                    and np.array_equal(action[0], actions[i])):
                raise ValueError(f"Output differs from recorded inference {episode.name}/{i}")
        filename = episode.name + ".npz"
        np.savez_compressed(args.output / filename, run_id=episode.name, inference_id=ids, sim_time_s=sim_time,
                            encoder_start_ns=stamps[:,0], encoder_end_ns=stamps[:,1],
                            actor_start_ns=stamps[:,2], actor_end_ns=stamps[:,3])
        durations = np.diff(stamps, axis=1)
        total = stamps[:,3] - stamps[:,0]
        intervals.append(np.column_stack((durations, total)))
        runs.append(dict(run_id=episode.name, file=filename, inference_wall=describe(total)))
    all_times = np.vstack(intervals)
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    report = dict(context="new offline replay on SIM development CPU, sequential order, no warmup",
                  wall_start_utc_ns=wall_start, wall_end_utc_ns=time.time_ns(), clock="perf_counter_ns",
                  clock_resolution_s=time.get_clock_info("perf_counter").resolution, cpu=cpu, model_sha256=FILES,
                  provider=policy.actor.get_providers(), record_utc_anchor="wall clock is separate from monotonic timestamps",
                  ort=ort.__version__, intra_op_threads=policy.actor.get_session_options().intra_op_num_threads,
                  inter_op_threads=policy.actor.get_session_options().inter_op_num_threads,
                  cpu_affinity=sorted(os.sched_getaffinity(0)), original_outputs_equal=True, runs=runs,
                  timings={name:describe(all_times[:,i]) for i,name in enumerate(("encoder","assembly","actor","total"))})
    (args.output / "timing.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
