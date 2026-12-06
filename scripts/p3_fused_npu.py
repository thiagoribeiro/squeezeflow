#!/usr/bin/env python3
"""Validate/benchmark a scratch-bounded IQ2 projection against the SDK GEMM."""

import argparse
import contextlib
import datetime as dt
import hashlib
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts.p2_npu import buffer_arguments, timing_summary
from scripts.p3_reference import matrix_fixture, weights_from_ggml


def local_allocation(image):
    """Count lowered FIFO/scratch payloads and core data reserves separately."""
    path = Path(image).parent / 'input_with_addresses.mlir'
    text = path.read_text()
    tiles = {
        name: (int(x), int(y)) for name, x, y in re.findall(r'(%\w+) = aie.tile\((\d+), (\d+)\)', text)}
    per_tile, data_reserves, buffers = {}, {}, []
    for line in text.splitlines():
        if ' = aie.buffer(' not in line:
            continue
        match = re.search(r'aie.buffer\((%\w+)\).*memref<(\d+)x', line)
        if match is None:
            raise ValueError('Unknown local buffer: ' + line)
        tile, count = match.groups()
        if 'v8bfp16ebs8' in line:
            size = 9
        elif re.search(r'memref<\d+xbf16>', line):
            size = 2
        else:
            scalar = re.search(r'memref<\d+x(?:ui|i|f)(8|16|32)>', line)
            if scalar is None:
                raise ValueError('Unknown local dtype: ' + line)
            size = int(scalar.group(1)) // 8
        key = ','.join(map(str, tiles[tile]))
        payload = int(count) * size
        is_reserve = 'core_data' in line
        target = data_reserves if is_reserve else per_tile
        target[key] = target.get(key, 0) + payload
        buffers.append({'tile': key, 'bytes': payload,
                        'kind': 'core_data_reserve' if is_reserve else 'fifo_or_scratch', 'ir': line.strip()})
    core_bytes = [value for key, value in per_tile.items() if int(key.split(',')[1]) >= 2]
    reserves = [int(v) for v in re.findall(r'(?<!measured_)data_size = (\d+) : i32', text)]
    if (not core_bytes or len(reserves) != len(core_bytes)
            or sorted(reserves) != sorted(data_reserves.values())):
        raise ValueError('Missing core payloads/data reserves in lowered program')
    return {'ir': str(path), 'buffers': buffers, 'buffer_payload_bytes_per_tile': per_tile,
            'core_buffer_payload_bytes': core_bytes, 'core_data_reserve_bytes': reserves,
            'total_buffer_payload_bytes': sum(per_tile.values()),
            'total_core_data_reserve_bytes': sum(reserves),
            'total_declared_local_bytes': sum(per_tile.values()) + sum(reserves),
            'measured_core_stack_bytes': [int(v) for v in re.findall(r'measured_stack_size = (\d+) : i32', text)],
            'excludes': ['code', 'stack', 'allocation alignment/gaps', 'host/runtime buffers']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--real-fixture', type=Path, default=ROOT / 'artifacts/p2/real-fixture')
    parser.add_argument('--iters', type=int, default=10)
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    if args.iters < 2 or args.rounds < 1:
        parser.error('Expected iters >= 2 and rounds >= 1')
    import numpy as np
    from ml_dtypes import bfloat16
    import aie.utils as utils
    from aie.utils import bfp
    from aie.iron.device import NPU2
    from aie.utils.benchmark import preflight, run_iters
    from iq2.fused import LAYOUT, pack_iq2_tiles, traffic_bytes
    from iq2.fused_operator import IQ2FusedProjection, IQ2FusedTileCheck
    from iq2.fixtures import random_blocks
    from iq2.oracle import Oracle
    from iq2.projection import projection_gemm
    from iq2.reference import bf16_bits

    out = ROOT / 'artifacts/p3' / dt.datetime.now(dt.timezone.utc).strftime('fused-npu-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(out / 'sdk.log')], force=True)
    report = {'status': 'running', 'runtime': 'hrx', 'hardware_dispatch': False,
              'scope': 'isolated_fused_prefill_projection', 'private_layout': LAYOUT,
              'runtime_ABI': ['A_bf16_words', 'packed_IQ2_bytes', 'C_bf16_words'],
              'expanded_weight_DDR_bytes': 0, 'inference_CPU_BFP_permutation': False,
              'rounding': {'IQ2_to_BF16': 'RNE', 'BFP_and_MAC_output': 'floor'},
              'timing_scope': 'host submit to completion, IQ2 decode + local packing + MAC + transfers',
              'tile_checks': [], 'projections': [], 'control_buffers_are_test_only': True}
    started = time.monotonic()

    def save():
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')

    def build(op, name, entry):
        logpath = out / (name + '-build.log')
        print('compile', name, flush=True)
        with logpath.open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            built = op.compile()
        entry.update(image=str(built.image), instructions=str(built.insts), build_log=str(logpath),
                     argument_order=[b.name for b in op.buffers], status='compiled')
        save()
        return built

    def tensors(op, given):
        mapping = {b.name: (utils.DEFAULT_TENSOR_CLASS(given[b.name]) if b.name in given
                   else utils.DEFAULT_TENSOR_CLASS(b.host_shape, dtype=b.host_dtype)) for b in op.buffers}
        return mapping, buffer_arguments(op, mapping)

    def call(op, operands):
        result = op(*operands)
        report['hardware_dispatch'] = True
        return result

    def exact(actual, expected, entry):
        try:
            np.testing.assert_array_equal(actual, expected)
        except AssertionError:
            mask = actual.reshape(-1) != expected.reshape(-1)
            ids = np.flatnonzero(mask)[:8]
            entry.update(status='failed', mismatch_count=int(mask.sum()), mismatch_indices=ids.tolist(),
                         actual=actual.reshape(-1)[ids].astype(np.float64).tolist(),
                         expected=expected.reshape(-1)[ids].astype(np.float64).tolist())
            save()
            raise

    def judge(gemm, a, w, produced, expected, entry):
        verdicts = gemm.judge({'A': a, 'B': w.T}, {'C': produced},
                             gemm.resolved().tolerance(), {'C': expected})
        entry['numerical_verdicts'] = {key: str(v) for key, v in verdicts.items()}
        error = produced.astype(np.float32) - expected.astype(np.float32)
        entry.update(reference_max_abs=float(np.abs(error).max()), reference_mean_abs=float(np.abs(error).mean()))
        if not all(bool(v) for v in verdicts.values()):
            entry['status'] = 'failed'
            np.save(out / 'numerical-failure-actual.npy', produced)
            np.save(out / 'numerical-failure-expected.npy', expected)
            save()
            raise RuntimeError('Projection failed the unchanged upstream numerical tolerance')

    try:
        if version('fastflow-sdk') != '0.1.0':
            raise RuntimeError('Requires the pinned fastflow-sdk==0.1.0')
        report['sdk_version'] = version('fastflow-sdk')
        report['toolchain_lock_sha256'] = hashlib.sha256((ROOT / 'toolchain-lock.json').read_bytes()).hexdigest()
        if not args.compile_only and not Path('/dev/accel/accel0').is_char_device():
            raise RuntimeError('Run in the host terminal; /dev/accel/accel0 is not exposed here')
        if utils.DEFAULT_TENSOR_CLASS.__module__ != 'aie.utils.hostruntime.hrxruntime.tensor':
            raise RuntimeError('Expected the native HRX runtime')
        if not args.compile_only:
            report['device'] = preflight().__dict__
        report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted((ROOT / 'src/iq2').glob('*')) if p.suffix in ('.py', '.cc')}
        for name in ('scripts/p3_fused_npu.py', 'scripts/p3_fused_reference.py', 'scripts/p2_npu.py',
                     'scripts/p3_reference.py'):
            report['source_sha256'][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        sdk = ROOT / '.venv/lib/python3.14/site-packages'
        for name in ('fastflow_sdk_compiler/include/aie_kernels/fused/mm_fused_mmul.h',
                     'fastflow_sdk_compiler/include/aie_api/detail/aie2p/array_helpers.hpp',
                     'iron/operators/flm/gemm/op.py', 'aie/utils/bfp.py', 'aie/utils/benchmark.py'):
            path = sdk / name
            report['source_sha256'][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        oracle = Oracle()
        real, rk, rn, metadata = matrix_fixture(args.real_fixture)
        report['real_fixture'] = metadata
        cases = [('asymmetric_synthetic', random_blocks(128 * 512 // 256), 512, 128),
                 ('real_gguf', real, rk, rn)]
        prepared, all_allocations = [], []
        with utils.set_current_device(NPU2()):
            checker = IQ2FusedTileCheck()
            report['tile_checker'] = {}
            build(checker, 'tile-checker', report['tile_checker'])
            # Smaller M,K,N must have exactly the same core-local payloads.
            small = IQ2FusedProjection(M=64, K=256, N=64, lanes=8)
            report['small_shape_compile'] = {'M': 64, 'K': 256, 'N': 64, 'lanes': 8}
            built = build(small, 'small-shape', report['small_shape_compile'])
            allocation = local_allocation(built.image)
            report['small_shape_compile']['local_allocation'] = allocation
            all_allocations.append(allocation)
            for name, raw, k, n in cases:
                cache_start = time.perf_counter()
                packed = pack_iq2_tiles(raw, k, n)
                cache_us = (time.perf_counter() - cache_start) * 1e6
                if pack_iq2_tiles(packed, k, n, inverse=True).tobytes() != raw:
                    raise AssertionError('Compressed weight-cache roundtrip failed')
                row = {'fixture': name, 'M': 256, 'K': k, 'N': n,
                       'IQ2_bytes': len(raw), 'private_cache_bytes': packed.nbytes,
                       'private_cache_sha256': hashlib.sha256(packed.tobytes()).hexdigest(),
                       'offline_cache_permutation_us_single_sample': cache_us,
                       'persistent_compressed_host_copies_in_this_test': 2,
                       'process_peak_memory_measured': False, 'padding_bytes': 0,
                       'variants': [], 'control': {}}
                report['projections'].append(row)
                gemm = projection_gemm(256, k, n)
                row['upstream_tolerance'] = str(gemm.resolved().tolerance())
                build(gemm, name + '-control', row['control'])
                variants = []
                for lanes in (1, 4, 8):
                    op = IQ2FusedProjection(M=256, K=k, N=n, lanes=lanes)
                    entry = {'lanes': lanes, 'DMA_payload_bytes_per_dispatch': traffic_bytes(256, k, n, lanes),
                             'timing_rounds': []}
                    row['variants'].append(entry)
                    built = build(op, name + '-' + str(lanes) + 'cores', entry)
                    allocation = local_allocation(built.image)
                    entry['local_allocation'] = allocation
                    all_allocations.append(allocation)
                    variants.append((op, entry))
                prepared.append((name, raw, k, n, packed, row, gemm, variants))
            core_payloads = {v for a in all_allocations for v in a['core_buffer_payload_bytes']}
            core_reserves = {v for a in all_allocations for v in a['core_data_reserve_bytes']}
            if len(core_payloads) != 1 or len(core_reserves) != 1:
                raise RuntimeError('Core-local allocation grew with M,K,N or lane count')
            report['scratch_bound'] = {'core_buffer_payload_bytes': next(iter(core_payloads)),
                                       'core_data_reserve_bytes': next(iter(core_reserves)),
                                       'core_total_declared_local_bytes': next(iter(core_payloads)) + next(iter(core_reserves)),
                                       'independent_of_M_K_N': True, 'native_validation_pending': args.compile_only}
            save()
            if not args.compile_only:
                for name, raw, k, n, packed, row, gemm, variants in prepared:
                    # Check the exact tile layout consumed by the new MAC before any multiplication.
                    tiles = packed.reshape(-1, 528)
                    for index in sorted({0, len(tiles) // 2, len(tiles) - 1}):
                        check = {'fixture': name, 'tile_index': index, 'status': 'running'}
                        report['tile_checks'].append(check)
                        tile = tiles[index]
                        w = bf16_bits(oracle(tile.tobytes())).view(bfloat16).reshape(8, 256)
                        order = w.reshape(8, 32, 8).transpose(1, 0, 2).reshape(-1)
                        expected = bfp.encode(order.astype(np.float32), rounding='floor').reshape(-1)
                        mapping, operands = tensors(checker, {'packed': tile})
                        for _ in range(2):
                            call(checker, operands)
                            exact(mapping['blocked'].numpy().reshape(-1), expected, check)
                        check.update(status='pass', bytes_exact=True, bytes=int(expected.nbytes))
                        print('local BFP tile', name, index, 'PASS', flush=True)
                        save()
                    weights = weights_from_ggml(raw, k, n, oracle)
                    rng = np.random.default_rng(42)
                    a = rng.standard_normal((256, k)).astype(bfloat16)
                    expected = gemm.reference(A=a, B=weights.T)
                    control, control_args = tensors(gemm, {'A': a, 'B': gemm.pack_b(weights.T)})
                    call(gemm, control_args)
                    control_c = control['C'].numpy().copy()
                    judge(gemm, a, weights, control_c, expected, row['control'])
                    row['control'].update(status='pass', timing_rounds=[])
                    linear = bfp.encode(weights.astype(np.float32), rounding='floor')
                    positions = np.arange(256) * 17 % k
                    onehot = np.zeros((256, k), bfloat16)
                    onehot[np.arange(256), positions] = 1
                    probe_expected = bfp.decode(linear.reshape(n, k // 8 * 9))[:, positions].T.astype(bfloat16)
                    native = []
                    first_c = None
                    for op, entry in variants:
                        print('correctness', name, op.lanes, 'cores', flush=True)
                        mapping, operands = tensors(op, {'A': a.view(np.uint16), 'packed': packed})
                        call(op, operands)
                        produced = mapping['C'].numpy().copy().view(bfloat16)
                        judge(gemm, a, weights, produced, expected, entry)
                        control_diff = produced.astype(np.float32) - control_c.astype(np.float32)
                        entry.update(control_bit_mismatches=int(np.count_nonzero(produced.view(np.uint16) != control_c.view(np.uint16))),
                                     control_max_abs=float(np.abs(control_diff).max()))
                        if first_c is None:
                            first_c = produced.copy()
                        else:
                            exact(produced.view(np.uint16), first_c.view(np.uint16), entry)
                        for label, probe_a, probe_c in [('onehot', onehot, probe_expected),
                                                      ('zeros', np.zeros_like(a), np.zeros((256, n), bfloat16))]:
                            probe, probe_args = tensors(op, {'A': probe_a.view(np.uint16), 'packed': packed})
                            call(op, probe_args)
                            exact(probe['C'].numpy().view(bfloat16), probe_c, entry)
                            entry[label + '_exact_values'] = True
                        call(op, operands)
                        exact(mapping['C'].numpy(), produced.view(np.uint16), entry)
                        entry.update(status='pass', cross_lane_bits_exact=True, repeated_calls_bits_exact=True)
                        native.append((op, entry, mapping, operands, produced.view(np.uint16).copy()))
                        save()
                    # Alternate lane order each round; full dispatch is the primary metric.
                    for round_index in range(args.rounds):
                        order = native if round_index % 2 == 0 else list(reversed(native))
                        for op, entry, mapping, operands, baseline in order:
                            print('benchmark', name, 'round', round_index, op.lanes, 'cores', flush=True)
                            measured = run_iters(op, *operands, warmup=1, iters=args.iters)
                            report['hardware_dispatch'] = True
                            entry['timing_rounds'].append(timing_summary(measured, args.iters))
                            call(op, operands)
                            exact(mapping['C'].numpy(), baseline, entry)
                            save()
                        measured = run_iters(gemm, *control_args, warmup=1, iters=args.iters)
                        row['control']['timing_rounds'].append(timing_summary(measured, args.iters))
                        call(gemm, control_args)
                        exact(control['C'].numpy().view(np.uint16), control_c.view(np.uint16), row['control'])
                        save()
                    row['status'] = 'pass'
                report['scratch_bound']['native_validation_pending'] = False
        report['status'] = 'compile_pass' if args.compile_only else 'fused_projection_pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - started
        save()
        print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    main()
