#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python=.venv/bin/python
args=()
if [[ "${1:-}" == "--synthetic-only" && $# == 1 ]]; then
    echo 'Synthetic throughput only; larger real-GGUF throughput remains pending.'
    if [[ -f artifacts/p1/real-fixture/provenance.json ]]; then
        args=(--real-fixture artifacts/p1/real-fixture)
    fi
else
    if [[ $# != 0 && !( $# == 2 && "$1" == "--gguf" ) ]]; then
        echo 'Usage: bash scripts/start-p2.sh [--synthetic-only | --gguf PATH]' >&2
        exit 2
    fi
    "$python" scripts/p1_fetch_fixture.py --blocks 4096 --output-dir artifacts/p2/real-fixture "$@"
    args=(--real-fixture artifacts/p2/real-fixture)
fi
"$python" scripts/p2_reference.py "${args[@]}"
"$python" scripts/p2_npu.py "${args[@]}"
