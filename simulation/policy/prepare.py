# Author: Codex (IIC)
"""Install the authors' verified stair-preview ONNX files on the simulation PC."""
import argparse
import hashlib
import io
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE.parent / "vendor" / "hiking_stair"
URL = "https://drive.usercontent.google.com/download?id=10tQylYHdKLVDVnmVHrygLB70neHnPdoF&export=download&confirm=t"
ZIP_HASH = "bbba90bdb77bbab19e74cbe9f556ea0b9330ea9d125ad8271d431aa0e37a6609"
FILES = {
    "exported/actor.onnx": "81b1af17d36ac1191e2654c35fb902d89c1efd96eea612c0a27d77c1edb5b61a",
    "exported/0-depth_encoder.onnx": "6da9f70e7f1cb3b37f02cac73fa16f6698afd427d9e44d833d345277a33b5b69",
    "params/env.yaml": "a024428440bbb4d5324e18fb0b24fbcca743e08210f960657d8f82055103c69e",
}

def verify(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("SHA-256 mismatch. Check the linked author's original ZIP / checkpoint version.")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="original ZIP downloaded from the authors' Google Drive")
    parser.add_argument("--dest", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    if all((args.dest / name).is_file() and
           hashlib.sha256((args.dest / name).read_bytes()).hexdigest() == expected
           for name, expected in FILES.items()):
        print(f"Verified existing stair checkpoint: {args.dest}")
        return
    if args.archive:
        contents = args.archive.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            contents = response.read(16 * 1024 * 1024 + 1)
    with ZipFile(io.BytesIO(verify(contents, ZIP_HASH))) as archive:
        for name, expected in FILES.items():
            data = verify(archive.read("data&model/checkpoints/parkour_onboard_preview_stair/" + name), expected)
            out = args.dest / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(out)
    print(f"Verified stair checkpoint: {args.dest}")


if __name__ == "__main__":
    main()
