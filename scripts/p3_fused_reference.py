#!/usr/bin/env python3
"""Verify compressed-cache ordering and DMA walks before fused hardware tests."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
os.environ['OPENBLAS_NUM_THREADS'] = '2'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from scripts.p3_reference import matrix_fixture, weights_from_ggml
from iq2.fused import LAYOUT, pack_iq2_tiles, input_taps
from iq2.fixtures import random_blocks
from iq2.oracle import Oracle
from iq2.reference import bf16_bits


def verify_walks(raw, m, k, n, oracle):
    packed = pack_iq2_tiles(raw, k, n)
    if pack_iq2_tiles(packed, k, n, inverse=True).tobytes() != bytes(raw):
        raise AssertionError('The compressed cache did not recover all original bytes')
    weights = weights_from_ggml(raw, k, n, oracle).view(np.uint16)
    activation_tags = np.arange(m * k, dtype=np.int64).reshape(m, k)
    output_tags = np.arange(m * n, dtype=np.int64).reshape(m, n)
    scattered = np.full((m, n), -1, np.int64)
    counts = np.zeros((m, n), np.int64)
    for n8 in range(n // 8):
        for mt in range(m // 64):
            a_tap, q_tap, c_tap = input_taps(m, k, n, n8, mt)
            expected_a = activation_tags[mt * 64:(mt + 1) * 64].reshape(64, k // 32, 32).transpose(1, 0, 2).reshape(-1)
            np.testing.assert_array_equal(a_tap.gather(activation_tags), expected_a)
            # Each cache record must decode as eight N rows of one K256 block.
            q_stream = q_tap.gather(packed)
            if mt == 0:
                for kb, tile in enumerate(q_stream.reshape(k // 256, 528)):
                    actual = bf16_bits(oracle(tile.tobytes())).reshape(8, 256)
                    np.testing.assert_array_equal(actual, weights[n8 * 8:(n8 + 1) * 8, kb * 256:(kb + 1) * 256])
            c_tap.scatter(output_tags[mt * 64:(mt + 1) * 64, n8 * 8:(n8 + 1) * 8], out=scattered)
            counts += c_tap.access_count()
    np.testing.assert_array_equal(scattered, output_tags)
    np.testing.assert_array_equal(counts, np.ones_like(counts))
    return packed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-fixture', type=Path, default=ROOT / 'artifacts/p2/real-fixture')
    args = parser.parse_args()
    out = ROOT / 'artifacts/p3'
    out.mkdir(exist_ok=True)
    report = {'status': 'running', 'hardware_dispatch': False, 'private_layout': LAYOUT,
              'native_MAC_emulated': False, 'cases': []}
    start = time.monotonic()
    try:
        oracle = Oracle()
        real, rk, rn, metadata = matrix_fixture(args.real_fixture)
        cases = [('asymmetric_synthetic', random_blocks(128 * 512 // 256), 128, 512, 128),
                 ('real_gguf', real, 256, rk, rn)]
        for name, raw, m, k, n in cases:
            packed = verify_walks(raw, m, k, n, oracle)
            report['cases'].append({'fixture': name, 'M': m, 'K': k, 'N': n, 'status': 'pass',
                                    'input_bytes': len(raw), 'private_bytes': packed.nbytes,
                                    'input_sha256': hashlib.sha256(raw).hexdigest(),
                                    'private_sha256': hashlib.sha256(packed.tobytes()).hexdigest(),
                                    'compressed_roundtrip': True, 'A_walk_exact': True,
                                    'IQ2_block_rows_exact': True, 'output_coverage_exactly_once': True})
            print(name, 'compressed order and DMA walks: PASS', flush=True)
        report['real_fixture'] = metadata
        report['status'] = 'pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - start
        (out / 'fused-host.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out / 'fused-host.json', flush=True)


if __name__ == '__main__':
    main()
