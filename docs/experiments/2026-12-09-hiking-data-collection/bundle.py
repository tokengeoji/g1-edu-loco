# Author: Codex (IIC)
"""Build, verify, or extract the SIM data ZIP with the Python standard library."""
import argparse
from collections import Counter
from contextlib import nullcontext
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import platform
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo
import zlib


CHUNK = 1024 * 1024
CATALOG = "bundle-files.csv.gz"
RECEIPT = "bundle.json"


def transfer(source, target=None):
    hasher = hashlib.sha256()
    for block in iter(lambda: source.read(CHUNK), b""):
        hasher.update(block)
        if target is not None:
            target.write(block)
    return hasher.hexdigest()


def sha256_file(path):
    with path.open("rb") as f:
        return transfer(f)


def pure_path(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Invalid relative member name {name!r}")
    return path


def record_catalog(rows):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("path", "bytes", "sha256"))
    writer.writerows(rows)
    return gzip.compress(output.getvalue().encode(), compresslevel=6, mtime=0)


def dataset_sources(args):
    for name in sorted(set(args.datasets)):
        if len(pure_path(name).parts) != 1 or name != str(pure_path(name)) or name == "study":
            raise ValueError(f"Expected a dataset directory name, received {name!r}")
        folder = args.runs / name
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError(f"Missing dataset directory {folder}")
        yield name, ((f.relative_to(args.runs).as_posix(), f) for f in sorted(folder.rglob("*")))

    if args.study_root:
        study_paths = (
            "AGENTS.md", "docs/sim", "docs/experiments/2026-12-07-stair-policy",
            "docs/experiments/2026-12-07-paper-original", "docs/experiments/2026-12-09-hiking-reproduction",
            "docs/experiments/2026-12-09-hiking-data-collection", "simulation/policy",
            "simulation/monitoring", "simulation/mujoco", "src/g1stairs/geometry",
        )
        files = []
        for name in study_paths:
            start = args.study_root / name
            if not start.exists():
                raise FileNotFoundError(start)
            candidates = start.rglob("*") if start.is_dir() else (start,)
            for f in candidates:
                if "__pycache__" in f.parts or f.name in (CATALOG, RECEIPT) or f.suffix == ".pyc":
                    continue
                files.append((str(PurePosixPath("study") / f.relative_to(args.study_root).as_posix()), f))
        yield "study", sorted(files)


def build(args):
    if not args.report.is_dir():
        raise ValueError("Create the report directory before building")
    protected = (args.bundle, args.report / CATALOG, args.report / RECEIPT)
    if any(path.exists() for path in protected):
        raise FileExistsError("Use new ZIP and report paths")
    rows = []
    counts = Counter()
    sizes = Counter()
    with ZipFile(args.bundle, "x", allowZip64=True) as archive:
        for name, paths in dataset_sources(args):
            for key, path in paths:
                if path.is_symlink():
                    raise ValueError(f"Unexpected symlink {path}")
                if path.is_dir():
                    continue
                if not path.is_file():
                    raise ValueError(f"Not a regular dataset file {path}")
                info = ZipInfo(key)
                info.compress_type = ZIP_STORED if path.suffix in {".npz", ".gz", ".png", ".jpg"} else ZIP_DEFLATED
                with path.open("rb") as raw, archive.open(info, "w", force_zip64=True) as member:
                    digest = transfer(raw, member)
                rows.append((key, info.file_size, digest))
                counts[name] += 1
                sizes[name] += info.file_size
            if not counts[name]:
                raise ValueError(f"Empty dataset group {name}")
        contents = record_catalog(rows)
        archive.writestr(ZipInfo(CATALOG), contents)
    receipt = dict(archive=args.bundle.name, archive_bytes=args.bundle.stat().st_size,
                   archive_sha256=sha256_file(args.bundle), catalog=CATALOG,
                   catalog_sha256=hashlib.sha256(contents).hexdigest(),
                   member_files=len(rows), uncompressed_data_bytes=sum(sizes.values()),
                   datasets={key: dict(files=counts[key], bytes=sizes[key]) for key in sorted(counts)},
                   python=platform.python_version(), zlib=zlib.ZLIB_RUNTIME_VERSION)
    with (args.report / CATALOG).open("xb") as f:
        f.write(contents)
    with (args.report / RECEIPT).open("x") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
        f.write("\n")


def check(args):
    receipt = json.loads(args.receipt.read_text())
    if args.bundle.stat().st_size != receipt["archive_bytes"] or sha256_file(args.bundle) != receipt["archive_sha256"]:
        raise ValueError("The archive bytes differ from the receipt")
    with ZipFile(args.bundle) as archive:
        contents = archive.read(CATALOG)
        if hashlib.sha256(contents).hexdigest() != receipt["catalog_sha256"]:
            raise ValueError("The member catalog differs from the receipt")
        rows = list(csv.DictReader(io.StringIO(gzip.decompress(contents).decode())))
        expected = {row["path"] for row in rows}
        names = archive.namelist()
        if (len(expected) != len(rows) or len(rows) != receipt["member_files"] or
                len(names) != len(rows) + 1 or set(names) != expected | {CATALOG}):
            raise ValueError("Unexpected archive members or catalog rows")
        prefix = pure_path(args.prefix) if args.prefix else None
        selected = [r for r in rows if prefix is None or prefix == pure_path(r["path"])
                    or prefix in pure_path(r["path"]).parents]
        if not selected:
            raise ValueError(f"No data at prefix {args.prefix}")
        if args.extract is not None:
            args.extract.mkdir(parents=True, exist_ok=False)
        for row in selected:
            key = pure_path(row["path"])
            if archive.getinfo(str(key)).file_size != int(row["bytes"]):
                raise ValueError(f"Size mismatch for {key}")
            output = nullcontext()
            if args.extract is not None:
                target = args.extract.joinpath(*key.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                output = target.open("xb")
            with archive.open(str(key)) as member, output as target:
                if transfer(member, target) != row["sha256"]:
                    raise ValueError(f"SHA-256 mismatch for {key}")
        print(f"Verified archive SHA-256 and {len(selected)} member files")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    create = sub.add_parser("build", help="pack source directories into a new ZIP")
    create.add_argument("runs", type=Path)
    create.add_argument("bundle", type=Path)
    create.add_argument("report", type=Path, help="new receipt and compressed catalog will be created here")
    create.add_argument("datasets", nargs="+")
    create.add_argument("--study-root", type=Path, help="include reports, data dictionaries and SIM code from this checkout")
    read = sub.add_parser("verify", help="verify all data or one selected prefix, optionally extracting it")
    read.add_argument("bundle", type=Path)
    read.add_argument("--receipt", type=Path, default=Path(__file__).with_name(RECEIPT))
    read.add_argument("--prefix", help="a dataset, episode, or member path")
    read.add_argument("--extract", type=Path, help="write verified files to this new directory")
    args = p.parse_args()
    if args.command == "build":
        build(args)
    else:
        check(args)


if __name__ == "__main__":
    main()
