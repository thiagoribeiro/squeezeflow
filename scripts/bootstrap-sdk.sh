#!/usr/bin/env bash
# Installs only into this project. Does not change drivers or system packages.
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
export PIP_CACHE_DIR="$project_root/artifacts/pip-cache"
mkdir -p "$PIP_CACHE_DIR"
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip --disable-pip-version-check install \
    --retries 0 --timeout 20 --only-binary=:all: -r requirements-sdk.txt
.venv/bin/python -m pip check
mkdir -p artifacts/p0
.venv/bin/python -m pip freeze --all > artifacts/p0/sdk-installed-requirements.txt
printf 'SDK installed in %s/.venv\n' "$project_root"
