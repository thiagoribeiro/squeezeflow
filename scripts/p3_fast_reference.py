#!/usr/bin/env python3
"""Exhaustive host check of candidate parsing, rounding and lossless padding."""

import hashlib
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'), OPENBLAS_NUM_THREADS='2')
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from iq2.fast import HostFastDecoder, align_records, pack_gemv_weights
from iq2.fixtures import cartesian, finite_scale_subscales, random_blocks
from iq2.oracle import Oracle
from iq2.reference import bf16_bits
from scripts.p3_decode_reference import fixtures


def main():
    out = ROOT / 'artifacts/p3/decode/fast-host.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'hardware_dispatch': False, 'cases': [],
              'scope': 'same_candidate_CPP_on_host; native vector selections and speed still require NPU'}
    try:
        kernels = {name: HostFastDecoder(name) for name in ('unrolled66', 'aligned68')}
        oracle = Oracle()
        for name, make in [('all_grid_sign_subscale', cartesian), ('all_finite_scales_x_subscales', finite_scale_subscales),
                           ('random', lambda: random_blocks(1024)),
                           ('real_Gemma_Q', lambda: fixtures()[1][1])]:
            raw = make()
            expected = bf16_bits(oracle(raw))
            aligned = align_records(raw)
            if align_records(aligned, inverse=True) != raw:
                raise AssertionError('Aligned record roundtrip failed')
            for decoder, kernel in kernels.items():
                np.testing.assert_array_equal(kernel(aligned if decoder == 'aligned68' else raw), expected)
            report['cases'].append({'fixture': name, 'blocks': len(raw) // 66, 'weights_checked_per_decoder': expected.size,
                                    'raw_sha256': hashlib.sha256(raw).hexdigest(), 'BF16_bits_exact_against_GGML': True})
            print(name, len(raw) // 66, 'blocks, both candidate decoders: PASS', flush=True)
        for name, raw, k, n, _ in fixtures():
            for decoder in kernels:
                packed = pack_gemv_weights(raw, k, n, decoder)
                if pack_gemv_weights(packed, k, n, decoder, inverse=True).tobytes() != raw:
                    raise AssertionError('Private matrix roundtrip failed: ' + name)
        paths = [ROOT / name for name in ('src/iq2/fast.py', 'src/iq2/kernel_fast.cc', 'src/iq2/kernel_source.py',
                                          'src/iq2/gemv.py', 'scripts/p3_fast_reference.py')]
        report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        report['status'] = 'candidate_host_reference_pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        out.write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out, flush=True)


if __name__ == '__main__':
    main()
