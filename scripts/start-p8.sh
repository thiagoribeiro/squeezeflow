#!/usr/bin/env bash
# P8: P7.1 decode + hybrid prompt path (NPU projections in batches of 16 tokens, CPU fp32 stages).
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python scripts/p8_run.py "$@"
