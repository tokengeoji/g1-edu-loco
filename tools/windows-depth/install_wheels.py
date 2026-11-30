# Author: Codex (IIC)
"""Install verified Windows wheels into a staging copy of embedded CPython."""
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile


def install_wheel(archive, runtime):
    site = runtime / "Lib" / "site-packages"
    scheme = {"purelib": site, "platlib": site, "scripts": runtime / "Scripts",
              "headers": runtime / "include", "data": runtime}
    with zipfile.ZipFile(archive) as wheel:
        for entry in wheel.infolist():
            if entry.is_dir():
                continue
            name = PurePosixPath(entry.filename)
            if name.is_absolute() or ".." in name.parts or any(c in entry.filename for c in (":", "\\")):
                raise ValueError(f"Invalid wheel path: {entry.filename}")
            if name.parts[0].endswith(".data"):
                _, kind, *relative = name.parts
                destination = scheme[kind].joinpath(*relative)
            else:
                destination = site / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with wheel.open(entry) as src, destination.open("xb") as dst:
                shutil.copyfileobj(src, dst)


def main():
    manifest_path, runtime = map(Path, sys.argv[1:])
    for item in json.loads(manifest_path.read_text("utf-8"))["wheels"]:
        print("Downloading " + item["url"].rsplit("/", 1)[-1], flush=True)
        digest = hashlib.sha256()
        with TemporaryFile() as archive:
            with urllib.request.urlopen(item["url"], timeout=60) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    digest.update(chunk)
                    archive.write(chunk)
            if digest.hexdigest() != item["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {item['url']}")
            archive.seek(0)
            install_wheel(archive, runtime)
    # The embedded distribution uses this file to isolate imports from system Python.
    (runtime / "python310._pth").write_bytes(b"python310.zip\r\n.\r\nLib\\site-packages\r\n")


if __name__ == "__main__":
    main()
