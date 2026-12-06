#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
.venv/bin/python scripts/build-p35-engine.py --shadow-diagnostic
.venv/bin/python scripts/p35_shadow_run.py
