#!/usr/bin/env bash
# Author: Codex (IIC)
# Runs inside the working container after its initial git clone.
set -eu -o pipefail
test -f /.dockerenv
cd /workspace/g1-edu-loco
actual_gpu=$(nvidia-smi --query-gpu=uuid,name,pci.bus_id --format=csv,noheader)
if [[ "$actual_gpu" != "${G1_EXPECTED_GPU_UUID:?}, NVIDIA RTX A6000, 00000000:67:00.0" ]]; then
    echo "Unexpected GPU inventory: $actual_gpu" >&2
    exit 2
fi

pin=/workspace/.jsj-g1-source-commit
ready=/workspace/.jsj-g1-prepared-commit
rev=$(git rev-parse HEAD)
if [[ ! -f "$pin" ]]; then
    printf '%s\n' "$rev" > "$pin.tmp"
    mv "$pin.tmp" "$pin"
fi
export G1_SOURCE_COMMIT
G1_SOURCE_COMMIT=$(cat "$pin")
if [[ "$rev" != "$G1_SOURCE_COMMIT" ]]; then
    echo "Checkout $rev differs from the initially selected jsj commit $G1_SOURCE_COMMIT" >&2
    exit 2
fi
if [[ ! -f "$ready" || $(cat "$ready") != "$rev" ]]; then
    bash simulation/isaaclab/prepare.sh
    printf '%s\n' "$rev" > "$ready.tmp"
    mv "$ready.tmp" "$ready"
fi
printf 'G1 workspace ready at %s on %s\n' "$rev" "$actual_gpu"
exec bash -i
