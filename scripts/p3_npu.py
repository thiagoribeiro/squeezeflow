#!/usr/bin/env python3
"""Validate a native IQ2/BFP bridge and a standalone FastFlowLM projection.

This bridge materializes one projection's BFP matrix externally and does
byte-only layout permutation on the host. It is not a fused model path.
"""

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
import traceback
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts.p2_npu import buffer_arguments, timing_summary
from scripts.p3_reference import matrix_fixture, weights_from_ggml


def bridge_allocation(image):
    """Count declared local buffers, including opaque nine-byte BFP blocks."""
    path = Path(image).parent / 'input_with_addresses.mlir'
    lines = [line.strip() for line in path.read_text().splitlines() if ' = aie.buffer(' in line]
    buffers = []
    for line in lines:
        match = re.search(r'memref<(\d+)x', line)
        if match is None:
            raise ValueError('Unexpected converter buffer shape: ' + line)
        count = int(match.group(1))
        if 'v8bfp16ebs8' in line:
            itemsize = 9
        else:
            scalar = re.search(r'memref<\d+xu?i(8|16|32)>', line)
            if scalar is None:
                raise ValueError('Unexpected converter dtype: ' + line)
            itemsize = int(scalar.group(1)) // 8
        buffers.append({'ir': line, 'payload_bytes': count * itemsize})
    return {'ir': str(path), 'buffers': buffers,
            'declared_local_bytes': sum(b['payload_bytes'] for b in buffers)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--real-fixture', type=Path, default=ROOT / 'artifacts/p2/real-fixture')
    parser.add_argument('--iters', type=int, default=10)
    args = parser.parse_args()
    if args.iters < 2:
        parser.error('Use at least two timed iterations')
    import numpy as np
    from ml_dtypes import bfloat16
    import aie.utils as utils
    from aie.utils import bfp
    from aie.iron.device import NPU2
    from aie.utils.benchmark import preflight, run_iters
    from iq2.bfp_operator import BFPEncode, IQ2ToBFP
    from iq2.projection import reorder_bfp, projection_gemm
    from iq2.fixtures import random_blocks, scale_edges, cartesian
    from iq2.reference import bf16_bits
    from iq2.oracle import Oracle

    out = ROOT / 'artifacts/p3' / dt.datetime.now(dt.timezone.utc).strftime('npu-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(out / 'sdk.log')], force=True)
    report = {'status': 'running', 'runtime': 'hrx', 'hardware_dispatch': False,
              'scope': 'isolated_prefill_projection_bridge', 'gemm_fused_with_decoder': False,
              'rounding': {'IQ2_to_BF16': 'RNE', 'BF16_to_BFP16': 'floor', 'ProjectionGEMM': 'floor'},
              'layout_permutation': 'host byte-only reorder of opaque 9-byte BFP blocks',
              'format_checks': [], 'decoder_bridge_checks': [], 'projections': []}
    start = time.monotonic()

    def save():
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')

    def build(operator, name, entry):
        logfile = out / (name + '-build.log')
        print(name, 'compiling; log:', logfile, flush=True)
        with logfile.open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            built = operator.compile()
        entry.update(image=str(built.image), instructions=str(built.insts), build_log=str(logfile),
                     argument_order=[b.name for b in operator.buffers], status='compiled')
        return built

    def tensors(operator, given):
        mapping = {}
        for operand in operator.buffers:
            mapping[operand.name] = (utils.DEFAULT_TENSOR_CLASS(given[operand.name]) if operand.name in given
                                    else utils.DEFAULT_TENSOR_CLASS(operand.host_shape, dtype=operand.host_dtype))
        return mapping, buffer_arguments(operator, mapping)

    def call(operator, call_args):
        result = operator(*call_args)
        report['hardware_dispatch'] = True
        return result

    def exact(actual, expected, entry):
        # Store useful mismatches even if the overall stage fails.
        try:
            np.testing.assert_array_equal(actual, expected)
        except AssertionError:
            def prefix(values):
                values = values.reshape(-1)[:32]
                if values.dtype == np.dtype(bfloat16):
                    values = values.astype(np.float32)
                return values.tolist()
            entry.update(status='failed', actual_prefix=prefix(actual), expected_prefix=prefix(expected))
            raise

    def bridge(raw, name, expected):
        entry = {'fixture': name, 'input_bytes': len(raw), 'output_bfp_bytes': expected.nbytes,
                 'full_external_bf16_bytes': 0, 'bf16_tile_bytes': 2048}
        report['decoder_bridge_checks'].append(entry)
        operator = IQ2ToBFP(nblocks=len(raw) // 66)
        built = build(operator, name + '-bridge', entry)
        entry['local_allocation'] = bridge_allocation(built.image)
        if args.compile_only:
            save()
            return None, None, None
        mapping, call_args = tensors(operator, {'packed': np.frombuffer(raw, np.uint8)})
        call(operator, call_args)
        actual = mapping['output'].numpy().copy()
        exact(actual, expected, entry)
        measured = run_iters(operator, *call_args, warmup=1, iters=args.iters)
        call(operator, call_args)
        exact(mapping['output'].numpy(), expected, entry)
        entry.update(status='pass', packing_bytes_exact=True,
                     bfp_payload_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
                     timing=timing_summary(measured, args.iters, len(raw) // 66 * 256))
        save()
        return actual, operator, call_args

    try:
        if version('fastflow-sdk') != '0.1.0':
            raise RuntimeError('P3 requires the pinned fastflow-sdk==0.1.0')
        report['sdk_version'] = version('fastflow-sdk')
        report['toolchain_lock_sha256'] = hashlib.sha256((ROOT / 'toolchain-lock.json').read_bytes()).hexdigest()
        if not args.compile_only and not Path('/dev/accel/accel0').is_char_device():
            raise RuntimeError('Run in the host terminal; /dev/accel/accel0 is not exposed here')
        if utils.DEFAULT_TENSOR_CLASS.__module__ != 'aie.utils.hostruntime.hrxruntime.tensor':
            raise RuntimeError('Expected the native HRX runtime')
        if not args.compile_only:
            report['device'] = preflight().__dict__
        oracle = Oracle()
        real, real_k, real_n, provenance = matrix_fixture(args.real_fixture)
        report['real_fixture'] = provenance
        report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted((ROOT / 'src/iq2').glob('*')) if p.suffix in ('.py', '.cc')}
        for name in ('scripts/p3_npu.py', 'scripts/p3_reference.py', 'scripts/p2_npu.py'):
            report['source_sha256'][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        with utils.set_current_device(NPU2()):
            # Direct packing checks isolate native BFP format from IQ2 decoding.
            encoder = BFPEncode()
            entry = {'fixture': 'direct_native_BFP_encoder'}
            build(encoder, 'BFP-encoder', entry)
            report['BFP_encoder_artifacts'] = entry
            rng = np.random.default_rng(42)
            controls = [('signed_zeros', np.tile(np.array([0, 0x8000], np.uint16), 512)),
                        ('known_mantissas', np.tile(np.array([1, -1, 0, .5, -.5, 1.984375, -1.984375, 0], bfloat16).view(np.uint16), 128)),
                        ('random_bf16', rng.standard_normal(1024).astype(bfloat16).view(np.uint16))]
            edge_words = bf16_bits(oracle(scale_edges()))
            controls += [('scale_edges_' + str(i), edge_words[i * 1024:(i + 1) * 1024]) for i in range(3)]
            for name, words in controls:
                expected = encoder.reference(words)
                row = {'fixture': name, 'status': 'compiled' if args.compile_only else 'running'}
                report['format_checks'].append(row)
                if not args.compile_only:
                    mapping, call_args = tensors(encoder, {'words': words})
                    for _ in range(2):
                        call(encoder, call_args)
                        exact(mapping['packed'].numpy(), expected, row)
                    row['status'] = 'pass'
                print('BFP format', name, row['status'], flush=True)
                save()

            for name, raw in [('scale_edges', scale_edges()), ('codebook_coverage', cartesian())]:
                expected = bfp.encode(bf16_bits(oracle(raw)).view(bfloat16).astype(np.float32), rounding='floor')
                bridge(raw, name, expected)

            cases = [('asymmetric_synthetic', random_blocks(128 * 512 // 256), 512, 128),
                     ('real_gguf', real, real_k, real_n)]
            for name, raw, k, n in cases:
                weights = weights_from_ggml(raw, k, n, oracle)
                linear = bfp.encode(weights.astype(np.float32), rounding='floor').reshape(-1)
                actual, _, _ = bridge(raw, name, linear)
                gemm = projection_gemm(256, k, n)
                resolved = gemm.resolved()
                row = {'fixture': name, 'M': 256, 'K': k, 'N': n, 'iq2_payload_bytes': len(raw),
                       'external_bfp_matrix_bytes': linear.nbytes,
                       'packing_geometry': {'k_tile': resolved.k_tile, 'n_tile': resolved.tile_n, 'ct_k': resolved.ct_k},
                       'upstream_tolerance': str(resolved.tolerance())}
                report['projections'].append(row)
                build(gemm, name + '-gemm', row)
                golden_packed = gemm.pack_b(weights.T)
                exact(reorder_bfp(linear, k, n), golden_packed, row)
                if args.compile_only:
                    save()
                    continue
                packing_start = time.perf_counter()
                packed = reorder_bfp(actual, k, n)
                row['host_byte_reorder_us'] = (time.perf_counter() - packing_start) * 1e6
                exact(packed, golden_packed, row)
                activation = rng.standard_normal((256, k)).astype(bfloat16)
                mapping, call_args = tensors(gemm, {'A': activation, 'B': packed})
                control_mapping, control_args = tensors(gemm, {'A': activation, 'B': golden_packed})
                call(gemm, call_args)
                produced = mapping['C'].numpy().copy()
                call(gemm, control_args)
                exact(produced.view(np.uint16), control_mapping['C'].numpy().view(np.uint16), row)
                expected = gemm.reference(A=activation, B=weights.T)
                verdicts = gemm.judge({'A': activation, 'B': weights.T}, {'C': produced},
                                      resolved.tolerance(), {'C': expected})
                row['numerical_verdicts'] = {key: str(value) for key, value in verdicts.items()}
                if not all(bool(value) for value in verdicts.values()):
                    row['status'] = 'failed'
                    raise RuntimeError('Projection failed the unchanged upstream numerical tolerance')
                error = produced.astype(np.float32) - expected.astype(np.float32)
                row.update(reference_max_abs=float(np.abs(error).max()), reference_mean_abs=float(np.abs(error).mean()))
                measured = run_iters(gemm, *call_args, warmup=1, iters=args.iters)
                call(gemm, call_args)
                exact(mapping['C'].numpy().view(np.uint16), produced.view(np.uint16), row)
                row['gemm_timing'] = timing_summary(measured, args.iters)

                # An exact probe checks orientation using the actual BFP values,
                # separately from the tolerance against the original BF16 W.
                positions = np.arange(256) * 17 % k
                onehot = np.zeros((256, k), dtype=bfloat16)
                onehot[np.arange(256), positions] = 1
                decoded_bfp = bfp.decode(linear.reshape(n, k // 8 * 9))
                probe_expected = decoded_bfp[:, positions].T.astype(bfloat16)
                probe_mapping, probe_args = tensors(gemm, {'A': onehot, 'B': packed})
                call(gemm, probe_args)
                exact(probe_mapping['C'].numpy(), probe_expected, row)
                row.update(status='pass', npu_BFP_bytes_match_sdk=True, native_projection_matches_control_bits=True,
                           onehot_orientation_exact=True,
                           onehot_comparison='exact BF16 values; signed zeros compare equal')
                print('projection', name, 'PASS', flush=True)
                save()
            allocations = {entry['local_allocation']['declared_local_bytes'] for entry in report['decoder_bridge_checks']}
            if len(allocations) != 1:
                raise RuntimeError('Decoder/packer local allocation grew with tensor size')
        report['status'] = 'compile_pass' if args.compile_only else 'projection_bridge_pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - start
        save()
        print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    main()
