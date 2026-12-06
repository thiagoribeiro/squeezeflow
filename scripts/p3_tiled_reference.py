#!/usr/bin/env python3
"""Independently check DMA walks for M64/M128/M256 work tiles."""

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
from iq2.fixtures import random_blocks
from iq2.fused import pack_iq2_tiles
from iq2.oracle import Oracle
from iq2.reference import bf16_bits
from iq2.tiled import tiled_taps, validate_tiled


def verify_tiled_walks(raw, m, k, n, rows, oracle):
    validate_tiled(m, k, n, rows)
    packed = pack_iq2_tiles(raw, k, n)
    assert pack_iq2_tiles(packed, k, n, inverse=True).tobytes() == bytes(raw)
    weights = weights_from_ggml(raw, k, n, oracle).view(np.uint16)
    activation = np.arange(m * k, dtype=np.int64).reshape(m, k)
    output = np.arange(m * n, dtype=np.int64).reshape(m, n)
    scattered = np.full((m, n), -1, np.int64)
    counts = np.zeros((m, n), np.int64)
    for n8 in range(n // 8):
        for mt in range(m // rows):
            a, q, c = tiled_taps(m, k, n, n8, mt, rows)
            expected = activation[mt * rows:(mt + 1) * rows].reshape(rows, k // 32, 32).transpose(1, 0, 2).reshape(-1)
            np.testing.assert_array_equal(a.gather(activation), expected)
            if mt == 0:
                for kb, tile in enumerate(q.gather(packed).reshape(k // 256, 528)):
                    actual = bf16_bits(oracle(tile.tobytes())).reshape(8, 256)
                    np.testing.assert_array_equal(actual, weights[n8 * 8:(n8 + 1) * 8, kb * 256:(kb + 1) * 256])
            c.scatter(output[mt * rows:(mt + 1) * rows, n8 * 8:(n8 + 1) * 8], out=scattered)
            counts += c.access_count()
    np.testing.assert_array_equal(scattered, output)
    np.testing.assert_array_equal(counts, np.ones_like(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-fixture', type=Path, default=ROOT / 'artifacts/p2/real-fixture')
    args = parser.parse_args()
    report = {'status': 'running', 'hardware_dispatch': False, 'native_MAC_emulated': False, 'cases': []}
    out = ROOT / 'artifacts/p3/tiled-host.json'
    out.parent.mkdir(exist_ok=True)
    try:
        oracle = Oracle()
        raw, k, n, metadata = matrix_fixture(args.real_fixture)
        report['real_fixture'] = metadata
        for name, data, m, ck, cn in [('synthetic_multi_M256_tile', random_blocks(128 * 512 // 256), 512, 512, 128),
                                      ('real_gguf', raw, 256, k, n)]:
            for rows in (64, 128, 256):
                verify_tiled_walks(data, m, ck, cn, rows, oracle)
                report['cases'].append({'fixture': name, 'M': m, 'K': ck, 'N': cn, 'rows': rows,
                                        'payload_sha256': hashlib.sha256(data).hexdigest(), 'status': 'pass'})
                print(name, 'tile M' + str(rows), 'DMA walks: PASS', flush=True)
        report['status'] = 'pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        out.write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out, flush=True)


if __name__ == '__main__':
    main()
