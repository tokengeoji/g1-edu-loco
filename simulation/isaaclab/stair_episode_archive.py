# Author: Codex (IIC)
"""Shared, compressed evidence for every lane in one vector rollout."""
from collections import defaultdict
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from shutil import disk_usage
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from simulation.isaaclab.stair_disk_recovery import ArchiveSpaceError, SPACE_RESERVE_BYTES, measured_archive_write



def require_archive_space(directory, bytes_needed):
    free = disk_usage(directory).free
    if bytes_needed + SPACE_RESERVE_BYTES > free:
        raise ArchiveSpaceError(directory, bytes_needed, free)


def file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _column_name(stream, name):
    return name if name.startswith(f"{stream}_") else f"{stream}_{name}"


def _compress(path, journals):
    # A normal NumPy-readable NPZ with one contiguous NPY member per column.
    # Read back only one bounded source chunk at a time.
    bytes_needed = sum(chunk.stat().st_size for table in journals.values() for chunk in table.files)
    require_archive_space(path.parent, bytes_needed)
    with measured_archive_write(path.parent, bytes_needed):
        return _write_compressed_archive(path, journals)


def _write_compressed_archive(path, journals):
    streams = {}
    with path.open("xb") as stream:
        with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for name, table in journals.items():
                if not table.files:
                    continue
                streams[name] = dict(rows=table.rows, columns={})
                for column, (dtype, shape) in table.layout.items():
                    key = _column_name(name, column)
                    shape = (table.rows, *shape)
                    streams[name]["columns"][key] = dict(dtype=dtype.str, shape=list(shape))
                    with archive.open(f"{key}.npy", "w", force_zip64=True) as member:
                        np.lib.format.write_array_header_2_0(member, dict(
                            descr=np.lib.format.dtype_to_descr(dtype), fortran_order=False, shape=shape,
                        ))
                        for chunk in table.files:
                            with np.load(chunk, allow_pickle=False) as stored:
                                column_array = np.ascontiguousarray(stored[column])
                                if column_array.nbytes:
                                    member.write(memoryview(column_array).cast("B"))
        stream.flush()
        os.fsync(stream.fileno())
    return streams


def _write_index(root, entry, *, newly_sealed):
    path = root / "index.jsonl"
    payload = (json.dumps(entry, sort_keys=True, allow_nan=False) + "\n").encode()
    with measured_archive_write(root, len(payload)), path.open("a+b") as index:
        fcntl.flock(index, fcntl.LOCK_EX)
        if not newly_sealed:
            index.seek(0)
            for line in index:
                if json.loads(line)["receipt_sha256"] == entry["receipt_sha256"]:
                    return
        require_archive_space(root, len(payload))
        index.write(payload)
        index.flush()
        os.fsync(index.fileno())


def write_episode_archive(output, directory, journals, receipt):
    """Seal a vector rollout and append a content-addressed index record."""
    staging = directory / "all-episodes"
    staging.mkdir()
    for table in journals.values():
        table.flush()
    dataset = staging / "episodes.npz"
    streams = _compress(dataset, journals)
    receipt["dataset"] = dict(path=dataset.name, sha256=file_sha256(dataset), streams=streams)
    payload = json.dumps(receipt, sort_keys=True, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    receipt_sha = sha256(payload).hexdigest()
    with measured_archive_write(staging, len(payload)), (staging / "receipt.json").open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    root = output / "all-rollouts"
    root.mkdir(exist_ok=True)
    destination = root / receipt_sha
    newly_sealed = True
    try:
        staging.rename(destination)
    except OSError:
        if not destination.is_dir() or file_sha256(destination / "receipt.json") != receipt_sha:
            raise
        newly_sealed = False
    for directory_path in (destination, root, output):
        descriptor = os.open(directory_path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    counts = defaultdict(int)
    for lane in receipt["lanes"]:
        counts[lane["outcome"]] += 1
    entry = dict(
        receipt_path=str((destination / "receipt.json").relative_to(output)), receipt_sha256=receipt_sha,
        dataset_sha256=receipt["dataset"]["sha256"], run_id=receipt["run_id"], policy_mode=receipt["policy_mode"],
        checkpoint_sha256=receipt["checkpoint_sha256"], behavior_policy_sha256=receipt["behavior_policy_sha256"],
        started_slots=len(receipt["lanes"]), outcomes=dict(counts), status=receipt["status"],
    )
    _write_index(root, entry, newly_sealed=newly_sealed)
    return entry


def restore_depth_history(actions, frames):
    """Recover the exact actor input and check it against the inference-time digest."""
    frame_ids = frames["depth_frame_id"]
    ids = actions["depth_history_frame_ids"]
    referenced = np.searchsorted(frame_ids, ids)
    if (np.any(referenced >= len(frame_ids)) or not np.array_equal(frame_ids[referenced], ids)
            or not np.array_equal(frames["depth_exposure_tick"][referenced], actions["depth_history_frame_ticks"])
            or np.any(actions["depth_history_frame_ticks"] > actions["episode_tick"][:, None])):
        raise ValueError("Actor depth history does not match the recorded exposure clocks")
    observed = frames["depth_processed"][referenced]
    for digest, image in zip(actions["depth_history_sha256"], observed):
        if sha256(image.tobytes(order="C")).digest() != digest.tobytes():
            raise ValueError("Reconstructed depth differs from the actual actor input")
    return observed


def load_archived_lane(receipt_path, slot, *, restore_depth=True, verify_digest=True):
    """Read one measured lane from an immutable rollout. No rows are inferred."""
    path = Path(receipt_path)
    if verify_digest and path.parent.name != file_sha256(path):
        raise ValueError("Invalid content address for stair archive receipt")
    receipt = json.loads(path.read_text())
    if receipt.get("archive_kind") != "all_started_episodes":
        raise ValueError("Expected an all-episodes rollout receipt")
    lane, = (lane for lane in receipt["lanes"] if lane["slot"] == slot)
    schema = receipt["dataset"]
    dataset = path.with_name(schema["path"])
    if verify_digest and file_sha256(dataset) != schema["sha256"]:
        raise ValueError("Stair archive NPZ checksum mismatch")
    arrays = {}
    with np.load(dataset, allow_pickle=False) as data:
        for stream, description in schema["streams"].items():
            key = f"{stream}_slot"
            mask = data[key] == slot
            if int(mask.sum()) != lane["stream_rows"][stream]:
                raise ValueError(f"Recorded row count differs for lane {slot}/{stream}")
            for name, layout in description["columns"].items():
                values = data[name]
                if list(values.shape) != layout["shape"] or values.dtype.str != layout["dtype"]:
                    raise ValueError(f"Recorded column differs from its schema: {name}")
                if name != key:
                    arrays[name.removeprefix("action_") if stream == "action" else name] = values[mask]
    if restore_depth and len(arrays.get("episode_tick", [])):
        arrays["depth_history"] = restore_depth_history(arrays, arrays)
    return lane, arrays
