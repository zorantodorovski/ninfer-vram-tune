#!/usr/bin/env bash
# Deterministic host-side checks; no GPU, model artifact, or network is needed.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_root"
python="$repo_root/.chirak/venv/bin/python"
if [[ ! -x "$python" ]]; then
  printf 'Missing %s; run .chirak/init.sh first.\n' "$python" >&2
  exit 1
fi

export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

"$python" scripts/check-test-entries.py
"$python" scripts/check-include-boundaries.py
# This one container case optionally imports NumPy and PyTorch; the rest of the
# host suite is intentionally kept lightweight and does not need an ML stack.
"$python" -m pytest -q -p no:cacheprovider \
  --deselect=tests/artifact/test_container.py::test_on_windows_an_object_with_several_planes_reaches_its_file_in_ascending_order \
  tests/artifact/test_container.py \
  tests/test_bench_matrix.py
