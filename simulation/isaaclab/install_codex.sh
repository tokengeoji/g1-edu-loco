#!/usr/bin/env bash
# Author: Codex (IIC)
# Install the native Codex CLI in the current training container.
set -eu -o pipefail
test -f /.dockerenv
version=0.175.0
if [[ -x /usr/local/bin/codex && $(/usr/local/bin/codex --version) == "codex-cli $version" ]]; then
    exit 0
fi
installer=$(mktemp)
trap 'rm -f "$installer"' EXIT
url="https://github.com/openai/codex/releases/download/rust-v$version/install.sh"
if command -v wget >/dev/null; then
    wget -q -O "$installer" "$url"
else
    curl -fsSL "$url" -o "$installer"
fi
printf '%s  %s\n' a1b306ce2341477eb7d1394055936020e2e1e2889ef02381b2265b57b37b991d "$installer" | sha256sum --check
CODEX_INSTALL_DIR=/usr/local/bin CODEX_NON_INTERACTIVE=1 sh "$installer" --release "$version"
/usr/local/bin/codex --version
