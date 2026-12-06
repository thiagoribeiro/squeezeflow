#!/usr/bin/env python3
"""Audit IQ2 matrix orientation and byte-only packing against pinned SDK code."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
os.environ['OPENBLAS_NUM_THREADS'] = '2'
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from ml_dtypes import bfloat16
from aie.utils import bfp
from aie.utils import set_current_device
from aie.utils.aie2p_emulation import round_bf16_bits
from aie.iron.device import NPU2
from iron.operators.flm.packing import pack_b
from iq2.projection import reorder_bfp, projection_gemm
from iq2.fixtures import random_blocks, real_fixture
from iq2.reference import bf16_bits
from iq2.oracle import Oracle
from iq2.bfp_operator import IQ2ToBFP


def matrix_fixture(directory):
    metadata = json.loads((directory / 'provenance.json').read_text())
    raw = real_fixture(directory)
    if metadata.get('ggml_type') != 16 or len(metadata.get('shape', [])) != 2:
        raise ValueError('Expected a two-dimensional IQ2_XXS GGUF tensor')
    k, n = metadata['shape']
    if len(raw) != k * n // 256 * 66:
        raise ValueError('The P3 fixture must contain the full tensor, not a partial tile sample')
    return raw, k, n, metadata


def weights_from_ggml(raw, k, n, oracle):
    if len(raw) != k * n // 256 * 66:
        raise ValueError('IQ2 payload length does not match the projection dimensions')
    # GGUF dims [K,N] have K contiguous. F.linear reads W[N,K]; SDK pack_b
    # takes its transpose B[K,N]. Preserve decoder BF16/RNE from P2.
    return bf16_bits(oracle(raw)).view(bfloat16).reshape(n, k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-fixture', type=Path, default=ROOT / 'artifacts/p2/real-fixture')
    args = parser.parse_args()
    out = ROOT / 'artifacts/p3'
    out.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'hardware_dispatch': False, 'rounding': 'floor',
              'orientation': 'GGUF dims [K,N], logical W[N,K], GEMM B=W.T',
              'bfp_group': '8 consecutive K values per N; [exponent,m0..m7], 9 bytes', 'cases': []}
    start = time.monotonic()
    try:
        oracle = Oracle()
        real, k, n, provenance = matrix_fixture(args.real_fixture)
        cases = [('asymmetric_synthetic', random_blocks(128 * 512 // 256), 512, 128),
                 ('real_gguf', real, k, n)]
        with set_current_device(NPU2()):
            for name, raw, k, n in cases:
                weights = weights_from_ggml(raw, k, n, oracle)
                linear = bfp.encode(weights.astype(np.float32), rounding='floor').reshape(-1)
                permuted = reorder_bfp(linear, k, n)
                direct_sdk = pack_b(weights.T, 256, 64, 8, 8, 16, bfp16=True, round_conv_even=False)
                np.testing.assert_array_equal(permuted, direct_sdk)
                np.testing.assert_array_equal(reorder_bfp(permuted, k, n, inverse=True), linear)
                converter = IQ2ToBFP(nblocks=len(raw) // 66)
                np.testing.assert_array_equal(converter.reference(np.frombuffer(raw, np.uint8)), linear)
                gemm = projection_gemm(256, k, n)
                np.testing.assert_array_equal(gemm.pack_b(weights.T), permuted)
                bfp_values = bfp.decode(linear.reshape(n, k // 8 * 9))
                delta = bfp_values - weights.astype(np.float32)
                activation = np.random.default_rng(42).standard_normal((256, k)).astype(bfloat16)
                a_bfp = bfp.quantize(activation.astype(np.float32), rounding='floor')
                estimate = round_bf16_bits(a_bfp @ bfp_values.T, rounding='floor').view(bfloat16)
                expected = gemm.reference(A=activation, B=weights.T)
                verdicts = gemm.judge({'A': activation, 'B': weights.T}, {'C': estimate},
                                      gemm.resolved().tolerance(), {'C': expected})
                if not all(bool(v) for v in verdicts.values()):
                    raise RuntimeError('Host packed-operand estimate exceeds the upstream GEMM budget')
                report['cases'].append({'fixture': name, 'K': k, 'N': n,
                    'iq2_bytes': len(raw), 'bfp_bytes': linear.nbytes,
                    'host_reference_bf16_bytes': weights.nbytes,
                    'byte_permutation_matches_sdk': True, 'inverse_permutation_exact': True,
                    'host_converter_reference': 'pass',
                    'host_projection_estimate_within_sdk_budget': True,
                    'host_projection_estimate_note': 'Matmul of quantized operands, not native accumulation simulation',
                    'bfp_conversion_max_abs': float(np.abs(delta).max()),
                    'bfp_conversion_mean_abs': float(np.abs(delta).mean())})
                print(name, (n, k), 'packing contract: PASS', flush=True)
        report['real_fixture'] = provenance
        sources = [Path(__file__), ROOT / 'src/iq2/projection.py', ROOT / 'src/iq2/bfp_operator.py',
                   Path(__import__('iron.operators.flm.packing', fromlist=['']).__file__),
                   Path(__import__('iron.operators.flm.gemm.op', fromlist=['']).__file__), Path(bfp.__file__),
                   ROOT / '.venv/lib/python3.14/site-packages/fastflow_sdk_compiler/include/aie_kernels/quant/q4nx_dequant.cc']
        report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        report['status'] = 'pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - start
        (out / 'host-contract.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out / 'host-contract.json', flush=True)


if __name__ == '__main__':
    main()
