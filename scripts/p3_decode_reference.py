#!/usr/bin/env python3
"""Audit decode call sites and validate single-token DMA against the GGML oracle."""

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'), OPENBLAS_NUM_THREADS='2')
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from ml_dtypes import bfloat16
from iq2.fixtures import random_blocks
from iq2.fused import pack_iq2_tiles
from iq2.gemv import gemv_taps, gemv_reference
from iq2.oracle import Oracle
from iq2.prefill_package import K, N, URL
from scripts.p3_reference import weights_from_ggml


def fixtures():
    weights = ROOT / 'artifacts/p3/prefill/weights'
    raw = (weights / 'gguf-iq2.bin').read_bytes()
    provenance = json.loads((weights / 'provenance.json').read_text())
    if (provenance.get('source') != URL or provenance.get('shape') != [K, N]
            or provenance.get('sha256') != hashlib.sha256(raw).hexdigest()):
        raise ValueError('Expected the audited Gemma IQ2 tensor from P3.4')
    return [('asymmetric_synthetic', random_blocks(128 * 512 // 256), 512, 128, None),
            ('real_Gemma_Q', raw, K, N, provenance)]


def audit_decode():
    import fastflow_sdk_compiler as compiler
    import fastflow_sdk_fastflowlm as flm
    sdk = Path(compiler.__file__).parent
    engine = flm.gemma4e_root() / 'src/detail/gemma4e_npu/gemma4e_npu.cpp'
    import iron.operators.flm.layer.design as design
    paths = [engine, Path(design.__file__), sdk / 'include/aie_kernels/flm_gemma4/decode_proj_main.cc',
             sdk / 'include/aie_kernels/linalg/mv_bf16.cc', sdk / 'include/aie_kernels/common/row_sums.h']
    text = engine.read_text()
    for marker in ('this->layers_run.execute()', 'FLM_OVERRIDE(swa_layer_run,', 'FLM_OVERRIDE(swa_layer,', 'FLM_OVERRIDE(swa_layer_mv,'):
        if marker not in text:
            raise ValueError('Pinned decode engine changed: ' + marker)
    return {'status': 'source_audit_pass',
            'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'call_sites': {'runlist': 'set_context_length: *_layer_run creates one fused layer run; forward executes layers_run',
                           'preemptible': 'forward: *_layer dispatches a whole layer immediately',
                           'short_prompt': 'prefill_mv: *_layer_mv dispatches a whole layer'},
            'prefill_Q_hook_is_decode_hook': False,
            'stock_projection': 'decode_proj_main.cc: proj_accumulate -> q4nx_accumulate; q/k/v share the fused projection stream',
            'isolated_operator_changes_engine': False,
            'integration_required': 'Modify the fused layer projection worker/weight stream for IQ2 Q, preserving norm, packet routing, K/V and runlist semantics; isolated GEMV is not an integrated decode hook'}


def verify_walks(raw, k, n, oracle):
    packed = pack_iq2_tiles(raw, k, n)
    assert pack_iq2_tiles(packed, k, n, inverse=True).tobytes() == raw
    w = weights_from_ggml(raw, k, n, oracle).view(np.uint16)
    reconstructed = np.zeros_like(w)
    coverage = np.zeros(n, np.int64)
    for lane in range(8):
        a, q, c = gemv_taps(k, n, lane)
        np.testing.assert_array_equal(a.gather(np.arange(k)), np.tile(np.arange(k), n // 64))
        rows = c.gather(np.arange(n)).reshape(n // 64, 8)
        stream = q.gather(packed).reshape(n // 64, k // 256, 528)
        for nr in range(n // 64):
            for kb in range(k // 256):
                tile = weights_from_ggml(stream[nr, kb].tobytes(), 256, 8, oracle).view(np.uint16)
                reconstructed[rows[nr], kb * 256:(kb + 1) * 256] = tile
        coverage += c.access_count()
        ca, cw, cc = gemv_taps(k, n, lane, control=True)
        np.testing.assert_array_equal(ca.gather(np.arange(k)), np.arange(k))
        np.testing.assert_array_equal(cw.gather(w).reshape(-1, k), w[rows.reshape(-1)])
        np.testing.assert_array_equal(cc.gather(np.arange(n)), rows.reshape(-1))
    np.testing.assert_array_equal(coverage, np.ones(n))
    np.testing.assert_array_equal(reconstructed, w)


def main():
    out = ROOT / 'artifacts/p3/decode'
    out.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'hardware_dispatch': False, 'native_MAC_emulated': False, 'cases': []}
    try:
        report['decode_audit'] = audit_decode()
        oracle = Oracle()
        for name, raw, k, n, provenance in fixtures():
            verify_walks(raw, k, n, oracle)
            w = weights_from_ggml(raw, k, n, oracle)
            for position in (0, 255, 256, k - 1):
                a = np.zeros(k, bfloat16); a[position] = 1
                np.testing.assert_array_equal(gemv_reference(a, w), w[:, position])
            report['cases'].append({'fixture': name, 'K': k, 'N': n, 'raw_sha256': hashlib.sha256(raw).hexdigest(),
                                    'provenance': provenance, 'streamed_weights_exact': True,
                                    'C_coverage_exactly_once': True, 'onehot_host_model': 'pass'})
            print(name, 'single-token DMA + reference: PASS', flush=True)
        report['status'] = 'host_contract_pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        (out / 'host-reference.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out / 'host-reference.json', flush=True)


if __name__ == '__main__':
    main()
