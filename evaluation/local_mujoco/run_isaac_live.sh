#!/usr/bin/env bash
# Run the pinned Isaac Lab installation, never a host pip installation.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
name=jsj-g1-isaaclab-local
batch=0
headless=1
for arg in "$@"; do
    case "$arg" in
        -h|--help) exec python3 isaac_eval.py --help ;;
        --batch) batch=1; headless=1 ;;
        --gui) headless=0 ;;
    esac
done
if ! docker inspect "$name" >/dev/null 2>&1; then
    echo "먼저 $PWD/setup_isaac_local.sh 를 실행하세요." >&2
    exit 1
fi
[[ "$(docker inspect --format '{{.Image}}' "$name")" == "$(docker image inspect --format '{{.Id}}' jsj-g1-isaaclab:2.3.0)" ]]
[[ "$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/workspace/local-eval"}}{{.Source}}{{end}}{{end}}' "$name")" == "$PWD" ]]
if (( ! headless )); then
    : "${DISPLAY:?로컬 X11 데스크톱에서 실행하세요.}"
    xhost +local:docker >/dev/null
fi
if [[ "$(docker inspect -f '{{.State.Running}}' "$name")" != true ]]; then
    docker start "$name" >/dev/null
fi
mkdir -p results/isaac/{public_stair,gpu0_u100,gpu1_u100}
mode=live
if (( batch )); then mode=batch; elif (( headless )); then mode=single; fi
log="$PWD/results/isaac/$mode-$(date +%Y%m%d-%H%M%S)-$$.log"
echo "Isaac Sim 로그  $log"
# Keep Kit diagnostics for troubleshooting, and show episode progress in the terminal.
if ! docker exec -u 0 -e DISPLAY="${DISPLAY:-}" -e G1_NO_WINDOW="$headless" -e PYTHONDONTWRITEBYTECODE=1 \
    -w /workspace/g1-edu-loco "$name" bash -c '
        export PYTHONPATH="/workspace/g1-edu-loco:/workspace/ort-lib:${PYTHONPATH:-}"
        if [[ "$G1_NO_WINDOW" == 1 ]]; then unset DISPLAY; fi
        ulimit -c 0
        exec /isaac-sim/python.sh -u /workspace/local-eval/isaac_eval.py "$@"
    ' isaac-live "$@" 2>&1 | tee "$log" | grep --line-buffered -E '^\[G1\]|^isaac_eval.py: error:'; then
    tail -35 "$log" >&2
    exit 1
fi
if (( batch )); then
    # Kit may exit with code 0 on an early window shutdown. Never join stale data.
    grep -q '^\[G1\] finished 24/24' "$log" || { tail -35 "$log" >&2; exit 1; }
    python3 isaac_comparison.py
    python3 tests/verify_isaac.py
    python3 render_isaac_replays.py
    python3 isaac_gallery.py --standalone
    python3 tests/verify_isaac_gallery.py
elif ! grep -qE '^\[G1\] (finished|closed)' "$log"; then
    tail -35 "$log" >&2
    exit 1
fi
