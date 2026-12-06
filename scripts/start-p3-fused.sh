#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
.venv/bin/python scripts/p3_fused_reference.py
.venv/bin/python scripts/p3_fused_npu.py "$@"
