#!/usr/bin/env bash
# Idempotent, offline environment setup for the host-only Chirak test gate.
# The native NInfer suite needs CUDA; this setup intentionally uses only Python's
# standard library so it can also prepare a machine without a GPU or nvcc.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v python3 >/dev/null 2>&1; then
    echo "init.sh: python3 not found; installing via chirak-apt-install" >&2
    sudo /usr/local/bin/chirak-apt-install python3
fi

python3 - <<'PY'
import sys

if sys.version_info < (3, 11):
    sys.exit(f"init.sh: Python 3.11+ required, found {sys.version.split()[0]}")
print(f"init.sh: python3 {sys.version.split()[0]} OK")
PY

# Keep the interpreter in the ignored workspace venv, shared by init and test.
venv_dir="${CHIRAK_VENV_DIR:-$ROOT/.venv}"
if [[ ! -x "$venv_dir/bin/python" ]]; then
    if ! python3 -c 'import venv' >/dev/null 2>&1; then
        echo "init.sh: Python venv support missing; installing via chirak-apt-install" >&2
        sudo /usr/local/bin/chirak-apt-install python3-venv
    fi
    python3 -m venv --without-pip "$venv_dir"
fi

"$venv_dir/bin/python" - <<'PY'
import sys

if sys.version_info < (3, 11):
    sys.exit(f"init.sh: venv Python 3.11+ required, found {sys.version.split()[0]}")
print(f"init.sh: workspace venv {sys.version.split()[0]} OK")
PY

# Byte-compilation checks the files used by the offline test without importing
# optional torch/numpy converters or requiring a CUDA toolchain.
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$venv_dir/bin/python" -m compileall -q \
    tools/artifact tools/bench/speed_of_light.py tests/test_speed_of_light.py

echo "init.sh: environment ready (offline host tests)"
