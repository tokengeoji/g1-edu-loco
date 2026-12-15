#!/usr/bin/env bash
# Author: Codex (IIC)
# Run in the dedicated Isaac Lab container using bash.
set -eu -o pipefail
test -f /.dockerenv
test -x /isaac-sim/python.sh
root=$(cd "$(dirname "$0")/../.." && pwd)
unitree=/workspace/unitree_rl_lab
revision=4960b84732b0c2ec593dccbfe963fda1bcd7b1e3
if [[ ! -d "$unitree" ]]; then
    git init --quiet "$unitree"
fi
if ! git -C "$unitree" cat-file -e "$revision^{commit}" 2>/dev/null; then
    git -C "$unitree" fetch --depth=1 https://github.com/unitreerobotics/unitree_rl_lab.git "$revision"
fi
git -C "$unitree" checkout --quiet --detach "$revision"
test -z "$(git -C "$unitree" status --porcelain --untracked-files=no)"
/isaac-sim/python.sh -m pip install --no-build-isolation -e "$unitree/source/unitree_rl_lab"
/isaac-sim/python.sh "$root/simulation/isaaclab/prepare_usd.py" /workspace/unitree_model
/isaac-sim/python.sh "$root/simulation/policy/prepare.py" --dest /workspace/stair-model
if [[ ! -x /usr/local/bin/codex ]]; then
    bash "$root/simulation/isaaclab/install_codex.sh"
fi
