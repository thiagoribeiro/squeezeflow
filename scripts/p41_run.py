#!/usr/bin/env python3
"""P4.1: whole-GGUF generation with single-token GEMV; same collector and gates as P4, plus GEMV evidence."""
import json
import os
from pathlib import Path
import re
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts')]
import p4_full_run

BUILD = ROOT / 'artifacts/p4/gemv-decode/engine'


def check_log(log, expected_logits):
    # A request that ends on EOS also computes that token's logits, which the
    # completion count excludes: allow at most one extra traversal per request.
    original = p4_full_run_check_log
    n = log.count('TOKEN_LOGITS_DONE')
    for extra in range(0, 3):
        if n == expected_logits + extra:
            return original(log, n)
    return original(log, expected_logits)


p4_full_run_check_log = p4_full_run.check_log


def main(argv=None):
    # P6: idle OpenMP threads must sleep; spinning teams of the CPU decode, K/V
    # and head workers otherwise compete for the 8 hardware threads (~40% slower).
    os.environ.setdefault('OMP_WAIT_POLICY', 'passive')
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prompt', help='User prompt (default: the P4 square(x) request)')
    known, rest = parser.parse_known_args(argv)
    p4_full_run.BUILD = BUILD
    p4_full_run.check_log = check_log
    before = set(BUILD.glob('run-*'))
    p4_full_run.main(rest, prompt=known.prompt and known.prompt + '\n', max_tokens=1024)
    run = max(set(BUILD.glob('run-*')) - before)
    log = (run / 'engine/server.log').read_text(errors='replace')
    for marker in ['GEMV_SELFTEST_PASS', 'GEMV_LOADED', 'GEMV_ROUTE']:
        if marker not in log: raise ValueError('Missing GEMV evidence: ' + marker)
    times = [dict((k, float(v)) for k, v in re.findall(r'(\w+)=([0-9.]+)', line.split('TIME', 1)[1]))
             for line in log.splitlines() if '[P41]' in line and ' TIME ' in line]
    result = json.loads((run / 'result.json').read_text())
    result['decode_path'] = 'prompt rows: NPU dequant + BF16 GEMM; new token: GGUF GEMV per matrix + single-dispatch Q5_K head'
    result['gemv_loaded'] = re.search(r'GEMV_LOADED (.*)', log).group(1).strip()
    result['per_token_timing_ms'] = times
    (run / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    for t in times:
        print(' '.join('%s=%.0f' % kv for kv in t.items()))
    print('Evidence:', run / 'result.json')


if __name__ == '__main__':
    main()
