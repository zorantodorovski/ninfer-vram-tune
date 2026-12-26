#!/usr/bin/env bash
# Deterministic, fully offline host test gate for Chirak.
# This does not claim CUDA/Mistral 5 runtime coverage: those tests require a
# configured native build and a CUDA toolchain/device. Run the real project
# suite separately on a suitably provisioned GPU host.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

venv_dir="${CHIRAK_VENV_DIR:-$ROOT/.venv}"
if [[ ! -x "$venv_dir/bin/python" ]]; then
    echo "test.sh: virtual environment not found; run .chirak/init.sh first" >&2
    exit 1
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$venv_dir/bin/python" -m unittest discover \
    -s tests -p 'test_speed_of_light.py' -v
