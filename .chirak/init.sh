#!/usr/bin/env bash
# Prepare the host tools and a reproducible, workspace-local Python test environment.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_root"

# Keep system package changes behind the provided installer.  Checking first makes
# repeated init runs inexpensive and avoids unnecessary apt updates.
packages=(
  build-essential
  cmake
  ninja-build
  pkg-config
  meson
  nasm
  zlib1g-dev
  libzstd-dev
  python3
  python3-venv
)
missing=()
for package in "${packages[@]}"; do
  if ! dpkg-query -W -f='${Status}' "$package" 2>/dev/null | grep -q 'install ok installed'; then
    missing+=("$package")
  fi
done
if (( ${#missing[@]} )); then
  if [[ ! -x /usr/local/bin/chirak-apt-install ]] || ! command -v sudo >/dev/null 2>&1; then
    printf 'Missing packages: %s\n' "${missing[*]}" >&2
    printf 'Install them with sudo /usr/local/bin/chirak-apt-install.\n' >&2
    exit 1
  fi
  sudo /usr/local/bin/chirak-apt-install "${missing[@]}"
fi

# The maintained test interpreter is Python 3.11.  The container may only provide
# a newer system Python, so bootstrap uv in a venv and keep its Python installation
# and test environment inside this checkout.
chirak_home="$repo_root/.chirak"
bootstrap="$chirak_home/bootstrap"
venv="$chirak_home/venv"
export UV_PYTHON_INSTALL_DIR="$chirak_home/python"
export UV_CACHE_DIR="$chirak_home/.uv-cache"

if [[ ! -x "$bootstrap/bin/uv" ]]; then
  python3 -m venv "$bootstrap"
  "$bootstrap/bin/python" -m pip install --disable-pip-version-check 'uv==0.11.11'
fi
uv="$bootstrap/bin/uv"
if ! "$uv" python find 3.11 >/dev/null 2>&1; then
  "$uv" python install 3.11
fi

if [[ ! -x "$venv/bin/python" ]] || \
   ! "$venv/bin/python" -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 11))' 2>/dev/null; then
  rm -rf -- "$venv"
  "$uv" venv --python 3.11 "$venv"
fi
if ! "$venv/bin/python" -c 'import pytest; raise SystemExit(pytest.__version__ != "8.3.5")' 2>/dev/null; then
  "$uv" pip install --python "$venv/bin/python" 'pytest==8.3.5'
fi

printf 'NInfer harness ready: %s\n' "$venv/bin/python"
