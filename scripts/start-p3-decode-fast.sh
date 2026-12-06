#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
.venv/bin/python scripts/p3_fast_reference.py
.venv/bin/python scripts/p3_decode_npu.py --compare-decoders "$@"
