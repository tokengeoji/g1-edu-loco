#!/usr/bin/env bash
# Author: Codex (IIC)
# Run the authors' native task and stop at the first G1 joint bound violation.
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)
data_dir="$repo/runs/instinctmj-author/assets/parkour"
artifacts="$repo/runs/instinctmj-author"
if [[ ! -f "$data_dir/model_57000.pt" ]]; then
    echo "Prepare the released checkpoint with python3 simulation/policy/upstream/fetch.py runs/instinctmj-author/assets/parkour" >&2
    exit 2
fi
mkdir -p "$artifacts/output" "$artifacts/cache"
trial=$(mktemp -d "$artifacts/output/play-XXXXXXXX")
echo "Recording: $trial" >&2
exec docker run --rm --network none --device nvidia.com/gpu=all --env MUJOCO_GL=egl \
    --env USER=sim --env TORCHINDUCTOR_CACHE_DIR=/tmp/instinct-home/.cache/torchinductor \
    --user "$(id -u):$(id -g)" \
    -v "$repo:/workspace:ro" -v "$data_dir:/data:ro" \
    -v "$artifacts/cache:/tmp/instinct-home/.cache" -v "$trial:/output" \
    --entrypoint python g1-jsj:instinctmj-6edbc19 \
    /workspace/simulation/policy/upstream/audit_play.py \
    --limits /workspace/docs/experiments/2026-12-07-paper-original/edu29-limits.json \
    --report /output/joints.json -- Instinct-Parkour-Target-Amp-G1-Play-v0 \
    --load-run /data --checkpoint-file /data/model_57000.pt \
    --device cuda:0 --num-envs 1 --viewer none --max-steps 300 "$@"
