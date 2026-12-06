#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
.venv/bin/python scripts/p3_cached_reference.py
.venv/bin/python scripts/p3_cached_npu.py "$@"
