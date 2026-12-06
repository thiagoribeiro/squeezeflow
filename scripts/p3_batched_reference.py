#!/usr/bin/env python3
"""Check the entire concatenated stream, including A's zero-stride repeat."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
os.environ['OPENBLAS_NUM_THREADS'] = '2'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from scripts.p3_reference import matrix_fixture, weights_from_ggml
from iq2.batched import batched_taps, validate_batched
from iq2.fixtures import random_blocks
from iq2.fused import pack_iq2_tiles
from iq2.oracle import Oracle
from iq2.reference import bf16_bits
from iq2.tiled import tiled_taps


def verify_batched_walks(raw, m, k, n, rows, oracle):
    validate_batched(m, k, n, rows)
    packed = pack_iq2_tiles(raw, k, n)
    if pack_iq2_tiles(packed, k, n, inverse=True).tobytes() != bytes(raw):
        raise AssertionError('Compressed cache roundtrip failed')
    weights = weights_from_ggml(raw, k, n, oracle).view(np.uint16)
    a_tags = np.arange(m * k, dtype=np.int64).reshape(m, k)
    c_tags = np.arange(m * n, dtype=np.int64).reshape(m, n)
    scattered = np.full((m, n), -1, np.int64)
    counts = np.zeros((m, n), np.int64)
    for lane in range(8):
        a, q, c = batched_taps(m, k, n, lane, rows)
        # Equality to concatenated proven task streams checks the transition
        # between N rounds, not just each tile's internal ordering.
        previous = [tiled_taps(m, k, n, nr * 8 + lane, 0, rows) for nr in range(n // 64)]
        np.testing.assert_array_equal(a.gather(a_tags), np.concatenate([p[0].gather(a_tags) for p in previous]))
        np.testing.assert_array_equal(q.gather(packed), np.concatenate([p[1].gather(packed) for p in previous]))
        c_stream = np.concatenate([p[2].gather(c_tags) for p in previous])
        np.testing.assert_array_equal(c.gather(c_tags), c_stream)
        c.scatter(c_stream, out=scattered)
        counts += c.access_count()
        # Independently decode the actual new Q stream back to logical W rows.
        stream = q.gather(packed).reshape(n // 64, k // 256, 528)
        for nr, chunk in enumerate(stream):
            first_row = (nr * 8 + lane) * 8
            for kb, tile in enumerate(chunk):
                actual = bf16_bits(oracle(tile.tobytes())).reshape(8, 256)
                np.testing.assert_array_equal(actual, weights[first_row:first_row + 8, kb * 256:(kb + 1) * 256])
    np.testing.assert_array_equal(scattered, c_tags)
    np.testing.assert_array_equal(counts, np.ones_like(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-fixture', type=Path, default=ROOT / 'artifacts/p2/real-fixture')
    args = parser.parse_args()
    report = {'status': 'running', 'hardware_dispatch': False, 'native_MAC_emulated': False, 'cases': []}
    out = ROOT / 'artifacts/p3/batched-host.json'
    out.parent.mkdir(exist_ok=True)
    try:
        real, rk, rn, metadata = matrix_fixture(args.real_fixture)
        report['real_fixture'] = metadata
        oracle = Oracle()
        for name, raw, k, n in [('asymmetric_synthetic', random_blocks(128 * 512 // 256), 512, 128),
                               ('real_gguf', real, rk, rn)]:
            verify_batched_walks(raw, 256, k, n, 256, oracle)
            report['cases'].append({'fixture': name, 'M': 256, 'K': k, 'N': n,
                                    'payload_sha256': hashlib.sha256(raw).hexdigest(),
                                    'concatenated_streams_exact': True, 'logical_weight_rows_exact': True,
                                    'C_coverage_exactly_once': True, 'status': 'pass'})
            print(name, 'batched DMA streams: PASS', flush=True)
        report['status'] = 'pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        out.write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out, flush=True)


if __name__ == '__main__':
    main()
