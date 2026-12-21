"""Check the portable HTML against the CSV, posters, videos and recorded PhysX poses."""
from base64 import b64decode
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from isaac_comparison import EPISODES, MODELS

results = ROOT / "results"
page = (results / "isaac_gallery_standalone.html").read_text()
csv = re.search(r'href="data:text/csv;base64,([^"]+)"', page)
assert csv and b64decode(csv[1], validate=True) == (results / "isaac_vs_mujoco.csv").read_bytes()
embedded = set()
for match in re.finditer(r'<script type="application/octet-stream" id="media-([^"]+)">([a-zA-Z0-9+/=]+)</script>', page):
    name = unquote(unescape(match[1]))
    path = (results / name).resolve()
    assert results in path.parents and name not in embedded
    assert b64decode(match[2], validate=True) == path.read_bytes(), name
    embedded.add(name)
expected = set()
for eid in EPISODES:
    for pattern in ("isaac/videos/{}.mp4", "isaac/videos/{}.jpg", "compare_grids/{}_compare.mp4",
                    "compare_grids/{}_poster.jpg"):
        expected.add(pattern.format(eid))
    base = results / "isaac" / "videos" / eid
    meta = json.loads(base.with_suffix(".json").read_text())
    assert meta["models"] == list(MODELS) and meta["episode_id"] == eid
    assert (meta["width"], meta["height"], meta["fps"]) == (1920, 540, 30)
    assert sha256(base.with_suffix(".mp4").read_bytes()).hexdigest() == meta["video_sha256"]
    for m in MODELS:
        pose = results / "isaac" / m / (eid + ".npz")
        assert sha256(pose.read_bytes()).hexdigest() == meta["replay_sha256"][m]
assert embedded == expected, embedded.symmetric_difference(expected)
print("Verified standalone gallery, 16 MP4s, 16 posters, CSV and 24 PhysX pose archives")
