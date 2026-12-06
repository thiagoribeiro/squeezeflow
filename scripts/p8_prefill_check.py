#!/usr/bin/env python3
"""P8: check PrefillProj (src/flm_iq2/prefill_proj.py) on real P7.1 layer blobs.

For each (layer, projection): M random bf16 tokens through the NPU operator,
compared per token with the exact model of the IQ2P arithmetic
(pack.matvec over the same GGUF blocks, fp32 bits). Token M-1 repeats token 0:
its outputs must equal token 0's bit for bit. Also times the dispatch.

The same operator built with G=1 runs the fused decode layer's own call
(iq2p::accumulate, one token at a time): the M-token kernel must equal it
bit for bit. That is the acceptance criterion.

The NPU's fp32 accumulation rounds a few percent of additions unlike the
numpy model (docs/P7.md, block_test.MacTest), so a small share of 1-ulp
differences is expected; they are counted, not hidden.

Evidence: artifacts/p8/prefill-check/run-*/result.json.
"""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/p8/npu-cache'), OPENBLAS_NUM_THREADS='2')
import numpy as np
from ml_dtypes import bfloat16

CASES = [(15, 'up_gate'), (0, 'down'), (4, 'q'), (15, 'o'), (2, 'down'), (19, 'up_gate')]


def layer_type(i):
    return ('global' if i % 5 == 4 else 'swa') + ('_skip' if i >= 15 else '')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--m', type=int, default=16)
    parser.add_argument('--cases', nargs='*', help='layer:proj, e.g. 15:up_gate')
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--g', type=int, default=4, help='tokens per register group in the kernel')
    parser.add_argument('--groups', type=int, default=0, help='groups per core the call computes (0: all)')
    args = parser.parse_args()
    cases = [(int(c.split(':')[0]), c.split(':')[1]) for c in args.cases] if args.cases else CASES

    from flm_iq2 import compact_layer
    compact_layer.apply()
    import aie.utils as utils
    from aie.iron.device import NPU2
    from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE
    from aie.utils.benchmark import run_iters
    from iron.operators.flm.layer.design import LayerDims, LayerType
    from flm_iq2 import compact as C, pack
    from flm_iq2.overlay import buffer_arguments
    from flm_iq2.prefill_proj import PrefillProj, pack_activations, unpack_result

    weights = ROOT / 'artifacts/p7/weights-compact'
    out = ROOT / 'artifacts/p8/prefill-check' / dt.datetime.now(dt.timezone.utc).strftime('run-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    report = {'status': 'running', 'M': args.m, 'G': args.g, 'groups': args.groups, 'cases': []}
    valid = 2 * args.g * args.groups if args.groups else args.m  # tokens the call computes
    rng = np.random.default_rng(0)
    try:
        with utils.set_current_device(NPU2()):
            for layer, name in cases:
                dims = LayerDims(FLM_GEMMA4_E2B_DECODE, LayerType(layer_type(layer)))
                w = dims.weights['qkv' if name == 'q' else name]
                n, k = (dims.dq, w.din) if name == 'q' else (w.dout, w.din)
                blob = np.fromfile(weights / ('blk.%02d.iq2p' % layer), np.uint8)
                offset = 2 * w.offset
                nb_r, nb_c = n // 32, k // 256
                grid = C.unorder(blob[offset:offset + nb_r * nb_c * C.BLOCK], nb_r, nb_c)
                natural = C.expand(grid.reshape(-1, C.BLOCK)).reshape(nb_r, nb_c, -1)
                x = rng.normal(0, 1, (args.m, k)).astype(bfloat16)
                x[valid - 1] = x[0]
                op = PrefillProj(blob_bytes=blob.size, offset=offset, K=k, N=n, M=args.m, G=args.g, groups=args.groups)
                t0 = time.time(); op.compile(); compile_s = time.time() - t0
                T = {'A': utils.DEFAULT_TENSOR_CLASS(pack_activations(x.view(np.uint16), args.m)),
                     'W': utils.DEFAULT_TENSOR_CLASS(blob),
                     'C': utils.DEFAULT_TENSOR_CLASS(np.zeros(n * args.m, np.float32))}
                op(*buffer_arguments(op, T))
                got = unpack_result(T['C'].numpy(), n, args.m, args.m, args.g)[:valid]
                # Control on the NPU: the decode layer's per-token iq2p::accumulate (G=1).
                ctl_op = PrefillProj(blob_bytes=blob.size, offset=offset, K=k, N=n, M=args.m, G=1)
                ctl_op.compile()
                T1 = dict(T, C=utils.DEFAULT_TENSOR_CLASS(np.zeros(n * args.m, np.float32)))
                ctl_op(*buffer_arguments(ctl_op, T1))
                ctl = unpack_result(T1['C'].numpy(), n, args.m, args.m, 1)[:valid]
                same_as_decode_kernel = bool(np.array_equal(got.view(np.int32), ctl.view(np.int32)))
                ref = np.stack([pack.matvec(natural, x[t].astype(np.float64)) for t in range(valid)]).astype(np.float32)
                g32, r32 = got.view(np.int32).astype(np.int64), ref.view(np.int32).astype(np.int64)
                mis = g32 != r32
                ulps = np.abs(g32 - r32)[mis]
                repeat_equal = bool(np.array_equal(got[0].view(np.int32), got[-1].view(np.int32)))
                rel = float(np.max(np.abs(got.astype(np.float64) - ref) / (np.abs(ref) + 1e-3)))
                timing = run_iters(op, *buffer_arguments(op, T), warmup=3, iters=args.iters)
                case = {'layer': layer, 'type': layer_type(layer), 'proj': name, 'K': k, 'N': n,
                        'kinds': sorted({int(v) for v in grid[:, :, C.TAG:C.TAG + 4].copy().view('<u4').reshape(-1)}),
                        'outputs': int(mis.size), 'mismatches': int(mis.sum()),
                        'ulp_histogram': {str(int(u)): int(c) for u, c in zip(*np.unique(ulps, return_counts=True))},
                        'max_rel': rel, 'nan': int(np.isnan(got).sum()), 'repeat_token_identical': repeat_equal,
                        'identical_to_decode_kernel': same_as_decode_kernel,
                        'decode_kernel_mismatches_vs_model': int((ctl.view(np.int32) != ref.view(np.int32)).sum()),
                        'npu_us_median': timing.npu.median_us, 'dispatch_us_median': timing.dispatch.median_us,
                        'weight_bytes': nb_r * nb_c * C.BLOCK, 'compile_s': compile_s}
                case['weights_GBps'] = case['weight_bytes'] / case['npu_us_median'] / 1e3
                report['cases'].append(case)
                print(json.dumps(case), flush=True)
                (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        report['status'] = 'measured'
    except BaseException as error:
        report.update(status='failed', error=repr(error)); raise
    finally:
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    main()
