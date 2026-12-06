#!/usr/bin/env python3
"""Check one DDR fill and bounded MemTile replay against the proven A stream."""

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
from scripts.p3_batched_reference import verify_batched_walks
from scripts.p3_reference import matrix_fixture
from iq2.batched import batched_taps
from iq2.cached import cached_taps, cached_traffic, cache_replay_tap, fill_parts, replay_parts, validate_cached
from iq2.fixtures import random_blocks
from iq2.oracle import Oracle


def verify_cached_walks(raw, m, k, n, rows, oracle):
    validate_cached(m, k, n, rows)
    verify_batched_walks(raw, m, k, n, rows, oracle)
    tags = np.arange(m * k, dtype=np.int64).reshape(m, k)
    for lane in range(8):
        a, q, c = cached_taps(m, k, n, lane, rows)
        previous_a, previous_q, previous_c = batched_taps(m, k, n, lane, rows)
        np.testing.assert_array_equal(a.gather(tags), tags.reshape(-1))
        self_cache = np.full((m, k), -1, np.int64)
        counts = np.zeros((m, k), np.int64)
        for part in fill_parts(m, k):
            if np.prod(part.sizes) * 2 > 131071 * 4:
                raise AssertionError('MemTile fill BD exceeds the hardware length limit')
            part.scatter(part.gather(tags), out=self_cache)
            counts += part.access_count()
        np.testing.assert_array_equal(counts, np.ones_like(counts))
        np.testing.assert_array_equal(self_cache, tags)
        parts = replay_parts(m, k)
        if any(np.prod(p.sizes) * 2 > 131071 * 4 for p in parts):
            raise AssertionError('MemTile replay BD exceeds the hardware length limit')
        one_pass = np.concatenate([part.gather(self_cache) for part in parts])
        emitted = np.tile(one_pass, n // 64)
        np.testing.assert_array_equal(emitted, previous_a.gather(tags))
        np.testing.assert_array_equal(emitted, cache_replay_tap(m, k, n, rows).gather(tags))
        # q/c descriptors remain bit-for-bit the same walks as the proven stream.
        for new, old in ((q, previous_q), (c, previous_c)):
            assert new.offset == old.offset and new.sizes == old.sizes and new.strides == old.strides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-fixture', type=Path, default=ROOT / 'artifacts/p2/real-fixture')
    args = parser.parse_args()
    report = {'status': 'running', 'hardware_dispatch': False, 'native_MAC_emulated': False, 'cases': []}
    out = ROOT / 'artifacts/p3/cached-host.json'
    out.parent.mkdir(exist_ok=True)
    try:
        raw, k, n, metadata = matrix_fixture(args.real_fixture)
        report['real_fixture'] = metadata
        for name, data, ck, cn in [('asymmetric_synthetic', random_blocks(128 * 512 // 256), 512, 128),
                                  ('real_gguf', raw, k, n)]:
            verify_cached_walks(data, 256, ck, cn, 256, Oracle())
            report['cases'].append({'fixture': name, 'M': 256, 'K': ck, 'N': cn,
                                    'payload_sha256': hashlib.sha256(data).hexdigest(),
                                    'DDR_fill_exactly_once': True, 'memtile_replay_stream_exact': True,
                                    'schedule_payload': cached_traffic(256, ck, cn), 'status': 'pass'})
            print(name, 'one DDR fill and cache replay: PASS', flush=True)
        report['status'] = 'pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        out.write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out, flush=True)


if __name__ == '__main__':
    main()
