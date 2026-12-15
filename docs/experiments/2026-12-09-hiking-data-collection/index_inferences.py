# Author: Codex (IIC)
"""Index original exposure, command, physics and contact-array rows by policy call."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np


def save_history(episode, output, policy, sensor):
    # Each 50 Hz tick appends the latest exposure, including repeated references to the same frame.
    times, captures = policy["time_s"], sensor["exposure_s"]
    current = np.searchsorted(captures, times, side="right") - 1
    assert np.all(current >= 0)
    ticks = np.arange(len(times))[:, None]
    ring = current[np.maximum(ticks + np.arange(-36, 1), 0)]
    delay = json.loads((episode / "manifest.json").read_text())["depth_delay_ticks"]
    selected = np.arange(1, 37, 5) - delay
    assert np.array_equal(ring[:, selected], policy["frame_id"])
    body_ticks = np.maximum(ticks + np.arange(-7, 1), 0)
    normalized = policy["normalized_body"][body_ticks]
    # The actor flattens each term's 8-sample history before concatenating the next term.
    slices = (slice(0,3), slice(3,6), slice(6,9), slice(9,38), slice(38,67), slice(67,96))
    body = np.concatenate([normalized[:,:,sl].reshape(len(times), -1) for sl in slices], axis=1)
    assert np.array_equal(body, policy["body_history"])
    np.savez_compressed(output / (episode.name + ".npz"), run_id=episode.name,
                        inference_id=policy["inference_id"], sim_time_s=times,
                        depth_ring_frame_id=ring, depth_ring_exposure_s=captures[ring],
                        encoder_selected_ring_slots=selected, body_source_inference_id=body_ticks,
                        body_source_sim_time_s=times[body_ticks])


def index(episode, writer, history_output):
    with np.load(episode / "policy_steps.npz") as policy, np.load(episode / "commands.npz") as commands, \
            np.load(episode / "depth_frames.npz") as sensor, np.load(episode / "physics_steps.npz") as physics:
        save_history(episode, history_output, policy, sensor)
        ids = policy["inference_id"]
        assert all(str(x["run_id"]) == episode.name for x in (policy, sensor, commands))
        assert str(physics["episode_id"]) == episode.name
        assert np.array_equal(ids, np.arange(len(ids))) and np.array_equal(ids, commands["inference_id"])
        t = policy["time_s"]
        assert np.array_equal(t, commands["time_s"])
        frames = policy["frame_id"]
        assert np.array_equal(frames, sensor["frame_id"][frames])
        exposure = sensor["exposure_s"][frames]
        assert np.array_equal(exposure, policy["exposure_s"])
        inference, steps, contact = physics["inference_id"], physics["physics_step"], physics["contact_step"]
        assert np.array_equal(steps, np.arange(len(steps))) and np.all(np.diff(inference) >= 0)
        assert np.all(np.diff(contact) >= 0)
        accepted = physics["accepted"]
        position = np.count_nonzero(commands["position_clip_mask"], axis=1)
        rate = np.count_nonzero(commands["rate_clip_mask"], axis=1)
        start, end = physics["time_pre_s"], physics["time_post_s"]
        for i in ids:
            first, stop = np.searchsorted(inference, [i, i+1])
            left, right = np.searchsorted(contact, [first, stop])
            rejected = steps[first:stop][~accepted[first:stop]]
            has_candidate = first < stop
            writer.writerow([episode.name, i, t[i], *frames[i], *exposure[i], position[i], rate[i],
                             first, stop, start[first] if has_candidate else "", end[stop-1] if has_candidate else "",
                             int(accepted[first:stop].sum()), " ".join(map(str, rejected)), left, right])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    episodes = sorted(x.parent for x in a.matrix.glob("M*/M*/policy_steps.npz"))
    if not episodes:
        p.error("No saved policy steps")
    a.output.mkdir(parents=True, exist_ok=False)
    history = a.output / "history"
    history.mkdir()
    file = a.output / "inferences.csv.gz"
    with file.open("xb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["run_id", "inference_id", "sim_time_s", *[f"frame_id_{k}" for k in range(8)],
                         *[f"exposure_s_{k}" for k in range(8)], "position_clipped_joints", "rate_clipped_joints",
                         "physics_row_start", "physics_row_stop_exclusive", "candidate_start_s", "candidate_end_s",
                         "accepted_steps", "rejected_physics_steps", "contact_row_start", "contact_row_stop_exclusive"])
        for episode in episodes:
            index(episode, writer, history)


if __name__ == "__main__":
    main()
