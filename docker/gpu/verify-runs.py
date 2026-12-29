#!/usr/bin/env python3
# Author: Codex (IIC)
"""Compare two copies of the runs tree without following symbolic links."""
import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import re
import stat
import sys


def entries(root):
    """Yield byte-sorted relative paths and an open parent directory for each."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def walk(parent, prefix):
        for name in sorted(map(os.fsencode, os.listdir(parent))):
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            path = prefix + name
            yield path, parent, name, info
            if stat.S_ISDIR(info.st_mode):
                child = os.open(name, flags, dir_fd=parent)
                try:
                    yield from walk(child, path + b"/")
                finally:
                    os.close(child)

    with ExitStack() as stack:
        fd = None
        for part in root.parts or (".",):
            fd = os.open(part, flags, dir_fd=fd)
            stack.callback(os.close, fd)
        yield from walk(fd, b"")


def stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def verify(root):
    digest = hashlib.sha256()
    before = {}
    files = directories = links = total = 0
    # NUL delimits path and link bytes. File sizes frame arbitrary binary data.
    for path, parent, name, info in entries(root):
        before[path] = stamp(info)
        if stat.S_ISDIR(info.st_mode):
            directories += 1
            digest.update(b"D" + path + b"\0")
        elif stat.S_ISLNK(info.st_mode):
            links += 1
            digest.update(b"L" + path + b"\0" + os.readlink(name, dir_fd=parent) + b"\0")
        elif stat.S_ISREG(info.st_mode):
            files += 1
            total += info.st_size
            digest.update(b"F" + path + b"\0" + str(info.st_size).encode() + b"\0")
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            with os.fdopen(fd, "rb") as stream:
                if stamp(os.fstat(fd)) != before[path]:
                    raise ValueError(f"File changed before reading {path!r}")
                remaining = info.st_size
                while remaining:
                    chunk = stream.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError(f"Short read {path!r}")
                    digest.update(chunk)
                    remaining -= len(chunk)
                if stamp(os.fstat(fd)) != before[path]:
                    raise ValueError(f"File changed during reading {path!r}")
        else:
            raise ValueError(f"Unsupported entry {path!r}")

    # Detect changes to files visited earlier, including additions and removals.
    if before != {path: stamp(info) for path, _, _, info in entries(root)}:
        raise ValueError("Runs changed during verification. Stop recording and retry.")
    print(f"files={files} directories={directories} symlinks={links} bytes={total}", file=sys.stderr)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/runs"))
    parser.add_argument("--expect", metavar="SHA256", help="fail if the tree hash differs")
    args = parser.parse_args()
    if args.expect is not None and not re.fullmatch("[a-fA-F0-9]{64}", args.expect):
        parser.error("--expect requires a 64-digit hexadecimal SHA-256")
    try:
        actual = verify(args.root)
    except (OSError, ValueError) as exc:
        sys.exit(f"Verification failed. {exc}")
    print(actual, flush=True)
    if args.expect and actual != args.expect.lower():
        sys.exit(f"Runs SHA-256 mismatch. Expected {args.expect.lower()}")


if __name__ == "__main__":
    main()
