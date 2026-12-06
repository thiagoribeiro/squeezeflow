#!/usr/bin/env bash
# P7: fused NPU decode layer over GGUF (IQ2P) weights.
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python scripts/p7_run.py "$@"
