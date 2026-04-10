#!/bin/bash
set -euo pipefail
# Prevent host VIRTUAL_ENV from confusing uv inside the container.
unset VIRTUAL_ENV
export UV_SYSTEM_PYTHON=1 UV_BREAK_SYSTEM_PACKAGES=1
# Use uv from /opt/uv/bin (bind-mounted from host, avoids
# making /usr/local/bin read-only which blocks script installs).
export PATH=/opt/uv/bin:$PATH
export UV_LINK_MODE=copy
# Redirect all pip variants to uv pip.
_fast_pip() {
  local args=()
  for a in "$@"; do
    [ "$a" = "--no-cache-dir" ] && continue
    args+=("$a")
  done
  /opt/uv/bin/uv pip "${args[@]}"
}
pip()  { _fast_pip "$@"; }
pip3() { _fast_pip "$@"; }
export -f _fast_pip pip pip3
python3() {
  if [ "${1:-}" = "-m" ] && [ "${2:-}" = "pip" ]; then
    shift 2
    _fast_pip "$@"
  else
    command python3 "$@"
  fi
}
export -f python3
source /home/user/environment/setup.sh
