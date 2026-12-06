#!/usr/bin/env python3
"""Compile or execute the isolated IQ2 -> BF16 proof on HRX/NPU2."""

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--real-fixture', type=Path, help='Directory containing extracted payload/provenance')
    args = parser.parse_args()
    import numpy as np
    import aie.utils as utils
    from aie.iron.device import NPU2
    from iron.common.testing import run_test
    from aie.utils.verify import Tolerance
    from iq2.operator import IQ2Decode
    from iq2.fixtures import random_blocks, cartesian, scale_edges, real_fixture
    from iq2.reference import repack_soa, bf16_bits
    from iq2.oracle import Oracle
    out = ROOT / 'artifacts/p1' / dt.datetime.now(dt.timezone.utc).strftime('npu-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    report = {'status': 'running', 'runtime': 'hrx', 'hardware_dispatch': False,
              'output': 'BF16 bits, round-to-nearest ties-even',
              'implementation': 'scalar integer correctness kernel; one AIE2P core',
              'blocks_per_tile': 4, 'weights_per_tile': 1024,
              'gemm_fused': False, 'cases': []}
    start = time.monotonic()
    try:
        if not args.compile_only and not Path('/dev/accel/accel0').is_char_device():
            raise RuntimeError('Run in the host terminal: /dev/accel/accel0 is not exposed here')
        if utils.DEFAULT_TENSOR_CLASS.__module__ != 'aie.utils.hostruntime.hrxruntime.tensor':
            raise RuntimeError('HRX runtime was not selected')
        oracle = Oracle()
        with utils.set_current_device(NPU2()):
            cases = [('first_tile', random_blocks(4), 'synthetic'),
                     ('tile_boundary', random_blocks(12), 'synthetic'),
                     ('scale_edges', scale_edges(), 'synthetic'),
                     ('streamed_tiles', random_blocks(256), 'synthetic'),
                     ('grid_sign_scale_coverage', cartesian(), 'synthetic')]
            if args.real_fixture:
                cases.append(('real_gguf_tile', real_fixture(args.real_fixture), 'real_gguf'))
            for name, raw, origin in cases:
                for layout, packed in [('ggml66', raw), ('soa74', repack_soa(raw))]:
                    operator = IQ2Decode(nblocks=len(raw) // 66, weight_layout=layout)
                    entry = {'fixture': name, 'origin': origin, 'layout': layout,
                             'blocks': operator.nblocks, 'input_bytes': len(packed),
                             'input_payload_bpw': len(packed) * 8 / (operator.nblocks * 256),
                             'fifo_payload_bytes': 2 * (operator.tile_bytes + 2048),
                             'output_bytes': operator.nblocks * 256 * 2,
                             'status': 'building'}
                    report['cases'].append(entry)
                    print(name, layout, 'building/running', flush=True)
                    built = operator.compile()
                    entry.update(image=str(built.image), instructions=str(built.insts))
                    if not args.compile_only:
                        expected = bf16_bits(oracle(raw))
                        metrics = {}
                        errors = run_test(operator, {'packed': np.frombuffer(packed, np.uint8)},
                                          {'output': expected}, tolerance=Tolerance.exact(), timed_iters=10,
                                          record=lambda key, value: metrics.update({key: float(value)}))
                        report['hardware_dispatch'] = True
                        if errors:
                            raise RuntimeError('IQ2 output mismatch: ' + str(errors))
                        entry.update(status='pass', metrics=metrics)
                    else:
                        entry['status'] = 'compiled'
                    print(name, layout, entry['status'], flush=True)
        report['status'] = 'compile_pass' if args.compile_only else 'pass'
        report['real_fixture_tested'] = bool(args.real_fixture) and not args.compile_only
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - start
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    main()
