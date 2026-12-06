#!/usr/bin/env python3
"""P4.1: NPU K-quant decoder (gguf_decode.cc) against GGML on every block of the Q2_K/Q4_K tensors and token_embd."""
import contextlib
import datetime as dt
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
import aie.utils as utils
from aie.iron.device import NPU2
from iq2.compact_gguf import MappedGGUF
from iq2.gguf_gemv import KQuantDecode
from iq2.gguf_reference import BYTES, GGUFOracle, records
from p2_npu import buffer_arguments

BATCH = 4096


def main():
    args = sys.argv[1:]
    fast = '--fast-iq2' in args  # IQ2_XXS through iq2_decode_fast (P6) instead of K-quants
    only = [a for a in args if not a.startswith('--')]  # optional tensor names
    out = ROOT / 'artifacts/p4/gemv-decode' / dt.datetime.now(dt.timezone.utc).strftime('kquant-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    complete = json.loads((ROOT / 'artifacts/p4/complete-model/result.json').read_text())
    report = {'status': 'running', 'tensors': [],
              'scope': 'every block, NPU decode vs GGML oracle, BF16 bits: ' + ('IQ2_XXS iq2_decode_fast' if '--fast-iq2' in sys.argv else 'vector K-quants')}
    save = lambda: (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    oracle = GGUFOracle(out / 'oracle')
    try:
        with MappedGGUF(complete['checkpoint']) as model, utils.set_current_device(NPU2()):
            op = KQuantDecode(nblocks=BATCH, fast=int(fast))
            with (out / 'build.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                op.compile()
            packed = utils.DEFAULT_TENSOR_CLASS(np.zeros(BATCH * 180, np.uint8))
            output = utils.DEFAULT_TENSOR_CLASS(np.zeros(BATCH * 256, np.uint16))
            names = [t['name'] for t in model.index['tensors']
                     if (t['ggml_type'] == 16 if fast else (t['ggml_type'] in (10, 12) or t['name'] == 'token_embd.weight'))]
            print('decoder image', op.compile().image, flush=True)
            for name in names:
                if only and name not in only:
                    continue
                kind = model.tensors[name]['ggml_type']
                size = BYTES[kind]
                with model.tensor(name) as view:
                    raw = np.frombuffer(bytes(view), np.uint8)
                blocks = raw.size // size
                started, mismatches, first = time.monotonic(), 0, None
                for offset in range(0, blocks, BATCH):
                    chunk = raw[offset * size:min(blocks, offset + BATCH) * size]
                    count = chunk.size // size
                    rec = np.zeros((BATCH, 180), np.uint8)
                    rec[:, 0] = kind
                    rec[:count] = records(kind, chunk.tobytes()).reshape(-1, 180)[:count]
                    packed.data[:] = rec.reshape(-1)
                    op(*buffer_arguments(op, {'packed': packed, 'output': output}))
                    got = output.numpy()[:count * 256]
                    want = oracle(kind, chunk.tobytes())
                    bad = np.flatnonzero(got != want)
                    if bad.size:
                        if first is None:
                            first = {'block': int(offset + bad[0] // 256), 'got': int(got[bad[0]]), 'want': int(want[bad[0]])}
                        mismatches += int(bad.size)
                entry = {'tensor': name, 'type': kind, 'blocks': blocks, 'mismatched_values': mismatches,
                         'first_mismatch': first, 'seconds': round(time.monotonic() - started, 1)}
                report['tensors'].append(entry)
                print(name, kind, blocks, 'mismatches', mismatches, first or '', flush=True)
                save()
        bad = [t for t in report['tensors'] if t['mismatched_values']]
        report['status'] = 'all_blocks_bit_exact' if not bad else 'mismatch'
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        save()
        print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    main()
