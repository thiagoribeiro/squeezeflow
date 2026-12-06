#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
.venv/bin/python scripts/build-p35-engine.py --rms-shadow
.venv/bin/python scripts/p35_shadow_run.py \
  --build-root artifacts/p3/engine-rms-shadow --target-trial 6 --max-steps 4 "$@"
