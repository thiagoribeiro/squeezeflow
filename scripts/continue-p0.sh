#!/usr/bin/env bash
# Host-only: measure a small baseline, then finish the official extension build.
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
if [[ $# -gt 1 ]]; then
    printf 'Usage: bash scripts/continue-p0.sh [--skip-baseline]\n' >&2
    exit 2
fi
case "${1:-}" in
    '') .venv/bin/python scripts/p0_baseline.py ;;
    --skip-baseline) ;;
    *) printf 'Usage: bash scripts/continue-p0.sh [--skip-baseline]\n' >&2; exit 2 ;;
esac
.venv/bin/python scripts/build-p0-override.py
