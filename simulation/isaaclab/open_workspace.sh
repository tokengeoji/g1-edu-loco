#!/usr/bin/env bash
# Author: Codex (IIC)
# Runs inside the working container after its initial git clone.
set -eu -o pipefail
test -f /.dockerenv
cd /workspace/g1-edu-loco
source simulation/isaaclab/workspace_gpu.sh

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
    if bash simulation/isaaclab/prepare.sh; then
        printf '%s\n' "$rev" > "$ready.tmp"
        mv "$ready.tmp" "$ready"
    else
        status=$?
        echo "G1 workspace setup incomplete (exit $status). Retry inside this container: exec bash simulation/isaaclab/open_workspace.sh" >&2
        if [[ -t 0 && -t 1 ]]; then
            exec bash -i
        fi
        exit "$status"
    fi
fi
printf 'G1 workspace ready at %s on %s\n' "$rev" "$actual_gpu"
exec bash -i
