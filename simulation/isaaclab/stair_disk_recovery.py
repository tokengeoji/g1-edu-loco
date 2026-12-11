# Author: Codex (IIC)
"""Keep a resumed stair trainer idle after its own evidence archive runs out of space."""
from contextlib import contextmanager
from errno import EDQUOT, ENOSPC, ENOSYS, EOPNOTSUPP
import json
import os
from pathlib import Path
import re
import tempfile
import time

SPACE_RESERVE_BYTES = 128 * 1024**2
STATUS = "archive-disk-status.json"
LEGACY_SIZE = re.compile(r"Stair episode archive needs ([0-9]+) B plus reserve")


class ArchiveSpaceError(OSError):
    """Carry the size of the archive operation that could not be written."""

    def __init__(self, directory, bytes_needed, free):
        super().__init__(ENOSPC, f"Stair episode archive needs {bytes_needed} B plus reserve; {free} B free", str(directory))
        self.bytes_needed = bytes_needed


@contextmanager
def measured_archive_write(directory, bytes_needed):
    try:
        yield
    except OSError as error:
        if error.errno != ENOSPC or isinstance(error, ArchiveSpaceError):
            raise
        free = os.statvfs(directory)
        raise ArchiveSpaceError(directory, bytes_needed, free.f_bavail * free.f_frsize) from error


def _replace_status(path, status):
    temporary = path.with_name(f".{path.name}.pending")
    with temporary.open("w") as stream:
        json.dump(status, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _staged_record(staging, bytes_needed, *, size_source):
    return dict(staging=staging.name, bytes_needed=bytes_needed, reserve_bytes=SPACE_RESERVE_BYTES,
                size_source=size_source, status="waiting")


def _staging_bytes(staging):
    return sum(path.stat().st_size for path in staging.glob("*.npz") if path.is_file())


def note_archive_failure(trace_root, staging, error):
    """Preserve the write requirement even when the archive process exits."""
    if isinstance(error, ArchiveSpaceError):
        status = _staged_record(staging, error.bytes_needed, size_source="failed_write")
    else:
        status = _staged_record(staging, _staging_bytes(staging), size_source="preserved_chunks_estimate")
    try:
        _replace_status(trace_root / STATUS, status)
    except OSError as status_error:
        if status_error.errno not in (ENOSPC, EDQUOT):
            raise
        # The retained staging directory still identifies this episode on next launch.


def _legacy_requirement(training, staging):
    for log_name in ("trainer.log", "trainer.previous.log"):
        log = training.parent / log_name
        if not log.is_file():
            continue
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 4 * 1024**2))
            tail = stream.read().decode(errors="replace")
        position = tail.rfind(f"preserved unsealed capture chunks at {staging}")
        if position >= 0:
            failure = tail[position:position + 16_384].split("\nStair trace disk exhausted", 1)[0]
            match = LEGACY_SIZE.search(failure)
            if match:
                return _staged_record(staging, int(match[1]), size_source="legacy_trainer_log")
    return _staged_record(staging, _staging_bytes(staging), size_source="preserved_chunks_estimate")


def _ready(trace_root, bytes_needed):
    stats = os.statvfs(trace_root)
    if stats.f_bavail * stats.f_frsize < bytes_needed + SPACE_RESERVE_BYTES or stats.f_favail == 0:
        return False
    try:
        with tempfile.TemporaryFile(dir=trace_root) as probe:
            if bytes_needed:
                try:
                    os.posix_fallocate(probe.fileno(), 0, bytes_needed)
                except OSError as error:
                    if error.errno not in (ENOSYS, EOPNOTSUPP):
                        raise
            probe.write(b"\0")
            probe.flush()
            os.fsync(probe.fileno())
    except OSError as error:
        if error.errno in (ENOSPC, EDQUOT):
            return False
        raise
    return True


def wait_for_archive_space(training, *, poll_seconds=10):
    """Start no new simulation after an archive ENOSPC until the failed size fits again."""
    trace_root = training / "partial-traces"
    marker = trace_root / STATUS
    try:
        save = json.loads(marker.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        save = {}
    if not isinstance(save, dict):
        save = {}
    stalled = {directory for directory in trace_root.glob("unsealed-*") if directory.is_dir()}
    saved_name = save.get("staging", "")
    if isinstance(saved_name, str) and saved_name.startswith(".recording-") and (trace_root / saved_name).is_dir():
        stalled.add(trace_root / saved_name)
    if not stalled:
        return
    staging = max(stalled, key=lambda directory: directory.stat().st_ctime_ns)
    if save.get("staging") == staging.name and isinstance(save.get("bytes_needed"), int):
        if save.get("status") == "recovered":
            return
        status = save
    else:
        status = _legacy_requirement(training, staging)
        try:
            _replace_status(marker, status)
        except OSError as error:
            if error.errno not in (ENOSPC, EDQUOT):
                raise
    while True:
        if _ready(trace_root, status["bytes_needed"]):
            try:
                _replace_status(marker, dict(status, status="recovered"))
            except OSError as error:
                if error.errno not in (ENOSPC, EDQUOT):
                    raise
            else:
                print(f"Archive storage recovered after {staging.name}. Resuming the stair trainer.", flush=True)
                return
        time.sleep(poll_seconds)
