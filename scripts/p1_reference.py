#!/usr/bin/env python3
"""Verify Python, reversible repacking and C++ core against extracted GGML C."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from ml_dtypes import bfloat16

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from iq2.reference import decode_ggml, decode_soa, repack_soa, restore_ggml, bf16_bits
from iq2.fixtures import cartesian, finite_scales, random_blocks, real_fixture
from iq2.oracle import Oracle
from iq2.kernel_source import HostKernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-fixture', type=Path)
    args = parser.parse_args()
    directory = ROOT / 'artifacts/p1'
    directory.mkdir(parents=True, exist_ok=True)
    oracle, kernels = Oracle(), {name: HostKernel(name) for name in ['ggml66', 'soa74']}
    report = {'status': 'running', 'hardware_dispatch': False,
              'oracle': 'original GGML function/tables; IEEE _Float16 adapter', 'cases': []}
    start = time.monotonic()
    try:
        cases = [('all_grid_sign_subscale_combinations', cartesian, 'synthetic'),
                 ('all_finite_fp16_scales', finite_scales, 'synthetic'),
                 ('random_multiblock', lambda: random_blocks(1024), 'synthetic')]
        if args.real_fixture:
            cases.append(('real_gguf_tile', lambda: real_fixture(args.real_fixture), 'real_gguf'))
        for name, create, origin in cases:
            raw = create()
            count = len(raw) // 66
            for offset in range(0, count, 256):
                chunk = raw[offset * 66:min(offset + 256, count) * 66]
                soa = repack_soa(chunk)
                if restore_ggml(soa) != chunk:
                    raise AssertionError('Repacking did not recover the original bytes')
                golden = oracle(chunk)
                np.testing.assert_array_equal(decode_ggml(chunk).view('u4'), golden.view('u4'))
                np.testing.assert_array_equal(decode_soa(soa).view('u4'), golden.view('u4'))
                target = golden.astype(bfloat16).view(np.uint16)
                np.testing.assert_array_equal(bf16_bits(golden), target)
                np.testing.assert_array_equal(kernels['ggml66'](chunk), target)
                np.testing.assert_array_equal(kernels['soa74'](soa), target)
            report['cases'].append({'name': name, 'origin': origin, 'blocks': count, 'weights': count * 256,
                                    'float32_bitwise': 'pass', 'bf16_bitwise': 'pass', 'round_trip': 'pass'})
            print(name, count, 'blocks: PASS', flush=True)
        report['status'] = 'pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - start
        (directory / 'host-reference.json').write_text(json.dumps(report, indent=2) + '\n')
        print(directory / 'host-reference.json', flush=True)


if __name__ == '__main__':
    main()
