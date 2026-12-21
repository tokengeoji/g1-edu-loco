#!/usr/bin/env bash
# ./run_live.sh --model gpu0_u100 --panel A --speed 1.0
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONTAINER="${G1_MUJOCO_CONTAINER:-jsj-g1-mujoco-official}"
IMAGE="${G1_MUJOCO_IMAGE:-g1-jsj:unitree-rl-mujoco}"
DISPLAY="${DISPLAY:-:0}"
ARGS=("$@")
ENV_ARGS=(-e G1_LIVE_IN_CONTAINER=1 -e "DISPLAY=$DISPLAY" -e MUJOCO_GL=glfw
          -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1)
TTY=()
if [[ -t 0 && -t 1 ]]; then TTY=(-it); fi

# The Python entry point selects native execution when the host has all assets.
if [[ "${G1_LIVE_REQUIRE_DOCKER:-0}" != 1 && "${USE_DOCKER_RUN:-0}" != 1 ]]; then
    exec python3 "$ROOT/view_live.py" "$@"
fi

# Only forward this display's X11 cookie. Never modify the X server access list.
STAGE=""
AUTH=""
cleanup() {
    if [[ -n "$AUTH" ]]; then rm -f -- "$AUTH"; fi
    if [[ -n "$STAGE" ]]; then
        docker exec "$CONTAINER" rm -rf -- "$STAGE" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT
if [[ " $* " != *" --headless-smoke "* ]] && command -v xauth >/dev/null; then
    AUTH="$(mktemp)"
    xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$AUTH" nmerge - || true
fi

# docker exec inherits existing mounts. A new container is needed if X11 is not mounted.
if [[ "${USE_DOCKER_RUN:-0}" != 1 ]] &&
   docker exec "$CONTAINER" test -d /tmp/.X11-unix 2>/dev/null; then
    STAGE="$(docker exec "$CONTAINER" mktemp -d /tmp/g1-local-eval-live.XXXXXXXX)"
    if [[ -s "$AUTH" ]]; then
        docker exec -i "$CONTAINER" sh -c 'umask 077; cat > "$1"' sh "$STAGE/xauth" < "$AUTH"
        ENV_ARGS+=(-e "XAUTHORITY=$STAGE/xauth")
    fi
    docker exec "$CONTAINER" mkdir "$STAGE/models"
    for item in simulation eval_matrix.json view_live.py; do
        docker cp "$ROOT/$item" "$CONTAINER:$STAGE/" >/dev/null
    done
    for ((i=0; i<${#ARGS[@]}; i++)); do
        case "${ARGS[i]}" in
            --model) i=$((i+1)); model="${ARGS[i]:-}"; prefix="" ;;
            --model=*) model="${ARGS[i]#--model=}"; prefix="--model=" ;;
            *) continue ;;
        esac
        [[ -n "$model" ]] || break
        if [[ ! -d "$model" ]]; then model="$ROOT/models/$model"; fi
        [[ -d "$model" ]] || { echo "Missing model: $model" >&2; exit 2; }
        model="$(realpath "$model")"
        [[ -f "$model/exported/actor.onnx" || -f "$model/actor.onnx" ]] ||
            { echo "Missing actor.onnx: $model" >&2; exit 2; }
        dest="$STAGE/models/$(basename "$model")"
        docker cp "$model" "$CONTAINER:$dest" >/dev/null
        ARGS[i]="${prefix}$dest"
        break
    done
    docker exec "${TTY[@]}" "${ENV_ARGS[@]}" -w "$STAGE" "$CONTAINER" python3 view_live.py "${ARGS[@]}"
else
    mounts=(-v /tmp/.X11-unix:/tmp/.X11-unix:ro -v "$ROOT:/eval:ro")
    if [[ -s "$AUTH" ]]; then
        mounts+=(-v "$AUTH:/tmp/g1-live.xauth:ro")
        ENV_ARGS+=(-e XAUTHORITY=/tmp/g1-live.xauth)
    fi
    if [[ -d "$HOME/g1-edu-loco-sim" ]]; then mounts+=(-v "$HOME/g1-edu-loco-sim:/workspace:ro"); fi
    docker run --rm "${TTY[@]}" "${ENV_ARGS[@]}" "${mounts[@]}" -w /eval "$IMAGE" python3 view_live.py "$@"
fi
