#!/usr/bin/env python3
"""Prove grouped math and the host lane model; native SIMD needs hardware."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from ml_dtypes import bfloat16

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from iq2.fixtures import cartesian, finite_scale_subscales, random_blocks, real_fixture
from iq2.reference import repack_soa, restore_ggml
from iq2.oracle import Oracle
from iq2.kernel_source import HostKernel
from iq2.consumer import signature, HostConsumer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-fixture', type=Path)
    args = parser.parse_args()
    out = ROOT / 'artifacts/p2'
    out.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'hardware_dispatch': False, 'native_aie_simd_executed': False,
              'vector_host_path': 'scalar lane model of native select/XOR, not AIE simulation', 'cases': []}
    start = time.monotonic()
    try:
        oracle, consumer = Oracle(), HostConsumer()
        kernels = {(layout, variant): HostKernel(layout, variant)
                   for layout in ('ggml66', 'soa74') for variant in ('scalar', 'grouped', 'vector')}
        cases = [('all_grid_sign_subscale_combinations', cartesian, 'synthetic'),
                 ('all_finite_scales_x_all_subscales', finite_scale_subscales, 'synthetic'),
                 ('random', lambda: random_blocks(1024, seed=29), 'synthetic')]
        if args.real_fixture:
            cases.append(('real_gguf', lambda: real_fixture(args.real_fixture), 'real_gguf'))
        for name, create, origin in cases:
            raw = create()
            count = len(raw) // 66
            for offset in range(0, count, 256):
                chunk = raw[offset * 66:min(offset + 256, count) * 66]
                expected = oracle(chunk).astype(bfloat16).view(np.uint16)
                if restore_ggml(repack_soa(chunk)) != chunk:
                    raise AssertionError('Repacking did not preserve the original bytes')
                for layout, packed in [('ggml66', chunk), ('soa74', repack_soa(chunk))]:
                    for variant in ('scalar', 'grouped', 'vector'):
                        np.testing.assert_array_equal(kernels[layout, variant](packed), expected)
                np.testing.assert_array_equal(consumer(expected), signature(expected))
            report['cases'].append({'fixture': name, 'origin': origin, 'blocks': count,
                                    'weights': count * 256, 'bf16_bitwise': 'pass', 'consumer': 'pass'})
            print(name, count, 'blocks: PASS', flush=True)
        report['status'] = 'pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - start
        (out / 'host-reference.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out / 'host-reference.json', flush=True)


if __name__ == '__main__':
    main()
