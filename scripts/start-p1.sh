#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python=.venv/bin/python
args=()
if [[ "${1:-}" == "--synthetic-only" && $# == 1 ]]; then
    echo 'Synthetic fixtures only; the real-GGUF check remains pending.'
else
    if [[ $# != 0 && !( $# == 2 && "$1" == "--gguf" ) ]]; then
        echo 'Usage: bash scripts/start-p1.sh [--synthetic-only | --gguf PATH]' >&2
        exit 2
    fi
    "$python" scripts/p1_fetch_fixture.py "$@"
    args=(--real-fixture artifacts/p1/real-fixture)
fi
"$python" scripts/p1_reference.py "${args[@]}"
"$python" scripts/p1_npu.py "${args[@]}"
