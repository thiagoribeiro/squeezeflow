#!/usr/bin/env bash
# Run in a host terminal with network and /dev/accel access.
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
python3 scripts/p0_audit.py
bash scripts/bootstrap-sdk.sh
export PATH="$project_root/.venv/bin:$PATH"
export FLM_DISABLE_UPDATE_CHECK=1
export NPU_CACHE_HOME="$project_root/artifacts/npu-cache"
export FLM_MODEL_PATH="$project_root/artifacts/models"
mkdir -p "$NPU_CACHE_HOME" "$FLM_MODEL_PATH"
python scripts/p0_audit.py
if [[ ! -c /dev/accel/accel0 ]]; then
    printf 'No accessible /dev/accel/accel0. Run in the host terminal.\n' >&2
    exit 1
fi
run_dir=$(mktemp -d "$project_root/artifacts/p0/self-test-XXXXXXXX")
if ! fastflow self-test --json > "$run_dir/self-test.json" 2> "$run_dir/self-test.stderr.txt"; then
    cat "$run_dir/self-test.json"
    cat "$run_dir/self-test.stderr.txt" >&2
    printf 'NPU self-test failed. Evidence: %s\n' "$run_dir" >&2
    exit 1
fi
cat "$run_dir/self-test.json"
printf 'NPU self-test passed. Evidence: %s\n' "$run_dir"
printf 'Next: measure a Q4NX baseline, then reproduce the official override.\n'
