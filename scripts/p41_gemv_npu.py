#!/usr/bin/env python3
"""P4.1: validate and time the multi-format GGUF GEMV on real Gemma tensors (isolated, no engine).

--stream tests GGUFGEMVStream, whose core program is shared by every shape of a type.
"""
import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'),
                  OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts')]
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as utils
from aie.iron.device import NPU2
from aie.utils.benchmark import run_iters
from iq2.compact_gguf import MappedGGUF
from iq2.gemv import gemv_reference
from iq2.gguf_gemv import (GGUFGEMV, GGUFGEMVStream, GGUFGEMV32, NAMES, STRIDE, pack, pack_rows,
                           stream_activation, stream_result, stream_result32)
from iq2.gguf_reference import GGUFOracle
from p2_npu import buffer_arguments

# One real tensor per (type, K, N) used by the text model; head tested on a slice.
CASES = [('blk.0.attn_q.weight', None), ('blk.0.attn_k.weight', None), ('blk.0.attn_v.weight', None),
         ('blk.0.attn_output.weight', None), ('blk.0.ffn_gate.weight', None), ('blk.0.ffn_down.weight', None),
         ('blk.15.ffn_up.weight', None), ('blk.15.ffn_down.weight', None), ('blk.0.inp_gate.weight', None),
         ('blk.0.proj.weight', None), ('per_layer_model_proj.weight', None), ('token_embd.weight', 8192)]


def weights(oracle, kind, raw, k, n):
    if kind == 30:
        return np.frombuffer(raw, np.uint16).reshape(n, k).view(bfloat16)
    return oracle(kind, raw).reshape(n, k).view(bfloat16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--iters', type=int, default=10)
    parser.add_argument('--only', help='Run only this tensor name')
    parser.add_argument('--stream', action='store_true', help='Shape-independent core program')
    parser.add_argument('--cores32', action='store_true', help='Shape-independent program on 32 cores')
    args = parser.parse_args()
    out = ROOT / 'artifacts/p4/gemv-decode' / dt.datetime.now(dt.timezone.utc).strftime('gemv-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    complete = json.loads((ROOT / 'artifacts/p4/complete-model/result.json').read_text())
    report = {'status': 'running', 'hardware_dispatch': False, 'scope': 'isolated multi-format GGUF GEMV, M=1',
              'arithmetic': 'GGUF block -> BF16/RNE in core; BF16 products, FP32 64-lane partials, BF16/RNE output',
              'cases': []}
    save = lambda: (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    oracle = GGUFOracle(out / 'oracle')
    cases = [c for c in CASES if not args.only or c[0] == args.only]
    try:
        with MappedGGUF(complete['checkpoint']) as model, utils.set_current_device(NPU2()):
            for name, rows in cases:
                t = model.tensors[name]
                kind, k, n = t['ggml_type'], t['shape'][0], rows or t['shape'][1]
                row_bytes = k // 256 * STRIDE[kind]
                with model.tensor(name) as view:
                    raw = bytes(view[:n * row_bytes])
                entry = {'tensor': name, 'type': NAMES[kind], 'K': k, 'N': n}
                report['cases'].append(entry)
                if args.cores32: args.stream = True
                op = (GGUFGEMV32 if args.cores32 else GGUFGEMVStream if args.stream else GGUFGEMV)(kind=kind, K=k, N=n)
                print('compile', name, NAMES[kind], k, n, flush=True)
                t0 = time.monotonic()
                with (out / (name + '-build.log')).open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    built = op.compile()
                entry.update(compile_s=round(time.monotonic() - t0, 1), image=str(built.image),
                             image_sha256=hashlib.sha256(Path(built.image).read_bytes()).hexdigest())
                save()
                if args.compile_only:
                    continue
                def operands(a, packed, k=k, n=n):
                    if args.stream:
                        return {'A': utils.DEFAULT_TENSOR_CLASS(stream_activation(a)),
                                'packed': utils.DEFAULT_TENSOR_CLASS(packed),
                                'C': utils.DEFAULT_TENSOR_CLASS(np.full(n * (k // 256), 0x7fc0, np.uint16))}
                    return {'A': utils.DEFAULT_TENSOR_CLASS(a.view(np.uint16)),
                            'packed': utils.DEFAULT_TENSOR_CLASS(packed),
                            'C': utils.DEFAULT_TENSOR_CLASS(np.full(n, 0x7fc0, np.uint16))}

                def result(mapping, k=k, n=n):
                    c = mapping['C'].numpy().copy()
                    if args.cores32: return stream_result32(c, k, n)
                    return stream_result(c, k, n) if args.stream else c

                w = weights(oracle, kind, raw, k, n)
                packed = pack_rows(kind, raw, k, n, 32) if args.cores32 else pack(kind, raw, k, n)
                rng = np.random.default_rng(7)
                probes = [('random', rng.standard_normal(k).astype(bfloat16)), ('zeros', np.zeros(k, bfloat16))]
                for pos in (0, k - 1):
                    onehot = np.zeros(k, bfloat16); onehot[pos] = 1
                    probes.append(('onehot_%d' % pos, onehot))
                checks = []
                for label, a in probes:
                    mapping = operands(a, packed)
                    op(*buffer_arguments(op, mapping))
                    report['hardware_dispatch'] = True
                    got = result(mapping)
                    model_bits = gemv_reference(a, w).view(np.uint16)
                    exact64 = (w.astype(np.float64) @ a.astype(np.float64))
                    gotf = got.view(bfloat16).astype(np.float64)
                    scale = max(np.abs(exact64).max(), 1e-30)
                    mism = int(np.count_nonzero(got != model_bits))
                    checks.append({'probe': label, 'host_lane_model_mismatches': mism,
                                   'max_abs_err_over_max': float(np.abs(gotf - exact64).max() / scale),
                                   'finite': bool(np.isfinite(gotf).all())})
                    if label.startswith('onehot') or label == 'zeros':
                        # One nonzero product: result must be exactly the decoded column.
                        expect = (w[:, int(label.split('_')[1])] if label.startswith('onehot') else np.zeros(n, bfloat16))
                        if not np.array_equal(got.view(bfloat16).astype(np.float32), expect.astype(np.float32)):
                            entry['checks'] = checks; entry['status'] = 'fail'; save()
                            raise RuntimeError('GEMV column check failed: %s %s' % (name, label))
                entry['checks'] = checks
                bad = [c for c in checks if c['max_abs_err_over_max'] > 1e-2 or not c['finite']]
                if bad:
                    entry['status'] = 'fail'; save()
                    raise RuntimeError('GEMV numerical check failed: %s %s' % (name, bad))
                mapping = operands(probes[0][1], packed)
                measured = run_iters(op, *buffer_arguments(op, mapping), warmup=1, iters=args.iters)
                times = [r.npu_time for r in measured.results] if hasattr(measured, 'results') else None
                entry.update(status='pass', timing=str(measured), compressed_bytes=len(raw),
                             weights=k * n)
                print(name, NAMES[kind], 'PASS', measured, flush=True)
                save()
        report['status'] = 'compile_pass' if args.compile_only else 'isolated_GEMV_pass'
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        save()
        print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    main()
