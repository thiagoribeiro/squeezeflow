#!/usr/bin/env python3
"""Check the official Q4NX dequant -> BFP16 -> GEMM contract before IQ2 work."""

import argparse
import datetime as dt
import importlib.util
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
# Set before importing aie: the selected tensor/runtime must be HRX.
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
os.environ['FLM_DISABLE_UPDATE_CHECK'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only', action='store_true')
    args = parser.parse_args()
    out = ROOT / 'artifacts/p0' / dt.datetime.now(dt.timezone.utc).strftime('operators-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(),
                        logging.FileHandler(out / 'run.log')])
    report = {'status': 'running', 'runtime': 'hrx', 'seed': 42,
              'compile_only': args.compile_only, 'hardware_dispatch': False,
              'steps': {}, 'sdk_version': '0.1.0'}
    started = time.monotonic()
    try:
        report['sdk_version'] = version('fastflow-sdk')
        if report['sdk_version'] != '0.1.0':
            raise RuntimeError('P0 requires the pinned fastflow-sdk==0.1.0')
        import numpy as np
        from ml_dtypes import bfloat16
        import aie.utils as utils
        from aie.iron.device import NPU2
        from aie.utils.aie2p_emulation import round_bf16
        from iron.common.testing import time_call, vectors
        from iron.operators.flm import q4nx

        if utils.DEFAULT_TENSOR_CLASS.__module__ != 'aie.utils.hostruntime.hrxruntime.tensor':
            raise RuntimeError('HRX tensor backend was not selected')
        source = ROOT / 'artifacts/upstream-sources/FastFlow-SDK/examples/iron/gemma4_gemm_dequant/build.py'
        spec = importlib.util.spec_from_file_location('official_override', source)
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        with utils.set_current_device(NPU2()):
            dequants, gemms = official.create_operators()
            dequant, gemm = dequants[0], gemms[0]
            report['shapes'] = {'M': gemm.M, 'K': gemm.K, 'N': gemm.N}
            fixtures = vectors(dequant, seed=42, **dequant.test.draw(dequant))
            weights = round_bf16(q4nx.dequantize(dequant.grid(fixtures['qw']))).T.copy()
            packed = gemm.pack_b(weights)
            np.testing.assert_array_equal(fixtures['out'], packed)
            report['steps']['host_packing_contract'] = 'pass'

            report['artifacts'] = {}
            for name, op in [('dequant', dequant), ('gemm', gemm)]:
                built = op.compile()
                report['artifacts'][name] = {'image': str(built.image), 'insts': str(built.insts)}
                report['steps'][name + '_compile'] = 'pass'
            if args.compile_only:
                report['status'] = 'compile_pass'
                return
            if not Path('/dev/accel/accel0').is_char_device():
                raise RuntimeError('Run in the host terminal: /dev/accel/accel0 is not exposed here')

            tensor = utils.DEFAULT_TENSOR_CLASS
            qw = tensor(fixtures['qw'])
            b = tensor(packed.shape, dtype=np.uint8)
            dequant(qw, b)
            report['hardware_dispatch'] = True
            np.testing.assert_array_equal(b.numpy(), packed)
            report['steps']['npu_dequant_exact_bytes'] = 'pass'

            activation = np.random.default_rng(42).standard_normal((gemm.M, gemm.K)).astype(bfloat16)
            a = tensor(activation)
            c = tensor((gemm.M, gemm.N), dtype=bfloat16)
            gemm(a, b, c)
            output = c.numpy()
            logical = {'A': activation, 'B': weights}
            expected = gemm.reference(**logical)
            tolerance = gemm.resolved().tolerance()
            verdicts = gemm.judge(logical, {'C': output}, tolerance, {'C': expected})
            report['gemm_tolerance'] = str(tolerance)
            report['gemm_verdicts'] = {k: str(v) for k, v in verdicts.items()}
            delta = output.astype(np.float32) - expected.astype(np.float32)
            report['gemm_error'] = {'max_abs': float(np.abs(delta).max()),
                                    'mean_abs': float(np.abs(delta).mean())}
            if not all(bool(v) for v in verdicts.values()):
                raise RuntimeError('GEMM output failed the upstream operator tolerance')
            report['steps']['npu_gemm_numerical'] = 'pass'
            report['timings'] = {}
            for name, op, buffers in [('dequant', dequant, (qw, b)),
                                       ('gemm', gemm, (a, b, c))]:
                metrics = {}
                time_call(op, *buffers, iters=10,
                          record=lambda key, value: metrics.update({key: float(value)}))
                report['timings'][name] = metrics
            report['status'] = 'pass'
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = str(exc)
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - started
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    main()
