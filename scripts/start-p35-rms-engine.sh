#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
.venv/bin/python scripts/build-p35-engine.py --rms-expression
.venv/bin/python scripts/p35_engine_run.py \
  --build-root artifacts/p3/engine-rms \
  --reuse-baseline artifacts/p3/engine-bridge/run-20261204T173512.429066Z/baseline "$@"
