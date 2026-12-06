#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
.venv/bin/python scripts/p3_prefill_prepare.py
.venv/bin/python scripts/build-p3-prefill.py
.venv/bin/python scripts/p3_prefill_run.py
