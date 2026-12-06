#!/usr/bin/env python3
"""Compare M64/128/256 IQ2 projections and non-projection diagnostic controls."""

import argparse
import contextlib
import datetime as dt
import hashlib
from importlib.metadata import version
import json
import logging
import math
import os
from pathlib import Path
import statistics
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
from scripts.p3_fused_npu import local_allocation
from scripts.p3_reference import matrix_fixture, weights_from_ggml


def summarize_rounds(rounds):
    """Preserve tails and between-round variation instead of discarding outliers."""
    samples = [sample for row in rounds for sample in row['dispatch_samples_us']]
    if not samples or any(not math.isfinite(v) or v <= 0 for v in samples):
        raise ValueError('Expected positive native dispatch samples')
    return {'n': len(samples), 'dispatch_pooled_median_us': statistics.median(samples),
            'round_dispatch_medians_us': [row['dispatch']['median_us'] for row in rounds],
            'dispatch_min_us': min(samples), 'dispatch_max_us': max(samples)}


def system_state():
    governor = Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor')
    return {'load_average_1_5_15min': os.getloadavg(),
            'cpu_governor': governor.read_text().strip() if governor.is_file() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--real-fixture', type=Path, default=ROOT / 'artifacts/p2/real-fixture')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--iters', type=int, default=10)
    args = parser.parse_args()
    if args.rounds < 2 or args.iters < 2:
        parser.error('Expected at least two rounds and two timed calls')
    import numpy as np
    from ml_dtypes import bfloat16
    import aie.utils as utils
    from aie.utils import bfp
    from aie.iron.device import NPU2
    from aie.utils.benchmark import preflight, run_iters
    from iq2.fixtures import random_blocks
    from iq2.fused import pack_iq2_tiles
    from iq2.fused_operator import IQ2FusedProjection
    from iq2.oracle import Oracle
    from iq2.projection import projection_gemm
    from iq2.tiled import MODES, expected_local_bytes, tiled_traffic
    from iq2.tiled_operator import IQ2TiledProjection

    out = ROOT / 'artifacts/p3' / dt.datetime.now(dt.timezone.utc).strftime('tiled-npu-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(out / 'sdk.log')], force=True)
    report = {'status': 'running', 'hardware_dispatch': False, 'runtime': 'hrx',
              'scope': 'isolated_prefill_tile_reuse_and_controlled_ablation',
              'lanes': 8, 'rounds': args.rounds, 'iters_per_round': args.iters,
              'diagnostics_are_projections': False,
              'diagnostic_limits': 'Disabled work changes overlap/backpressure; differences are not additive stage timings. mac_only uses zero local BFP weights.',
              'weight_DDR_expansion': False, 'benchmark_order_seed': 20261204,
              'timing_scope': 'Primary: actual HRX dispatch submit-to-completion, including programmed DMA and host/driver overhead. Secondary: Python call end-to-end.',
              'system_start': system_state(), 'cases': [], 'round_order': []}
    started = time.monotonic()

    def save():
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')

    def build(op, name, entry):
        path = out / (name + '-build.log')
        print('compile', name, flush=True)
        with path.open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            built = op.compile()
        entry.update(status='compiled', image=str(built.image), instructions=str(built.insts), build_log=str(path),
                     argument_order=[b.name for b in op.buffers])
        save()
        return built

    def tensors(op, given):
        mapping = {b.name: (utils.DEFAULT_TENSOR_CLASS(given[b.name]) if b.name in given
                   else utils.DEFAULT_TENSOR_CLASS(b.host_shape, dtype=b.host_dtype)) for b in op.buffers}
        return mapping, buffer_arguments(op, mapping)

    def call(op, operands):
        ret = op(*operands)
        report['hardware_dispatch'] = True
        return ret

    def exact(actual, expected, entry):
        try:
            np.testing.assert_array_equal(actual, expected)
        except AssertionError:
            entry['status'] = 'failed'
            np.save(out / 'failed-actual.npy', actual)
            np.save(out / 'failed-expected.npy', expected)
            save()
            raise

    def judge(gemm, a, w, produced, expected, entry):
        verdicts = gemm.judge({'A': a, 'B': w.T}, {'C': produced},
                             gemm.resolved().tolerance(), {'C': expected})
        entry['numerical_verdicts'] = {key: str(value) for key, value in verdicts.items()}
        if not all(bool(v) for v in verdicts.values()):
            entry['status'] = 'failed'
            np.save(out / 'failed-actual.npy', produced)
            np.save(out / 'failed-expected.npy', expected)
            save()
            raise RuntimeError('Failed the unchanged SDK numerical budget')

    try:
        if version('fastflow-sdk') != '0.1.0':
            raise RuntimeError('Requires the pinned fastflow-sdk==0.1.0')
        report['sdk_version'] = version('fastflow-sdk')
        report['toolchain_lock_sha256'] = hashlib.sha256((ROOT / 'toolchain-lock.json').read_bytes()).hexdigest()
        if not args.compile_only and not Path('/dev/accel/accel0').is_char_device():
            raise RuntimeError('Run in the host terminal; /dev/accel/accel0 is not exposed here')
        if utils.DEFAULT_TENSOR_CLASS.__module__ != 'aie.utils.hostruntime.hrxruntime.tensor':
            raise RuntimeError('Expected native HRX, refusing a CPU runtime')
        if not args.compile_only:
            report['device'] = preflight().__dict__
        paths = list((ROOT / 'src/iq2').glob('*.py')) + list((ROOT / 'src/iq2').glob('*.cc'))
        paths += [ROOT / name for name in ('scripts/p3_tiled_npu.py', 'scripts/p3_tiled_reference.py',
                  'scripts/p2_npu.py', 'scripts/p3_reference.py', 'scripts/p3_fused_npu.py')]
        sdk = ROOT / '.venv/lib/python3.14/site-packages'
        paths += [sdk / name for name in ('iron/operators/flm/gemm/op.py', 'aie/utils/bfp.py',
                  'aie/utils/benchmark.py', 'fastflow_sdk_compiler/include/aie_kernels/fused/mm_fused_mmul.h')]
        report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
        real, rk, rn, metadata = matrix_fixture(args.real_fixture)
        report['real_fixture'] = metadata
        cases = [('asymmetric_synthetic', random_blocks(128 * 512 // 256), 256, 512, 128),
                 ('real_gguf', real, 256, rk, rn)]
        prepared, allocations = [], {rows: set() for rows in (64, 128, 256)}
        with utils.set_current_device(NPU2()):
            # Keep the SDK control at its already validated M256 shape. Probe two
            # M256 work tiles separately against two such controls, without using
            # the SDK's M512 runtime sequence (it emits outstanding-DMA warnings).
            multi_tile_op = IQ2TiledProjection(M=512, K=512, N=128, rows=256)
            report['multi_tile_probe'] = {'M': 512, 'K': 512, 'N': 128, 'rows': 256,
                                          'control': 'two SDK M256 calls; correctness only, not a timed M512 SDK pipeline'}
            built = build(multi_tile_op, 'two-M256-tiles', report['multi_tile_probe'])
            allocation = local_allocation(built.image)
            report['multi_tile_probe']['local_allocation'] = allocation
            if allocation['total_declared_local_bytes'] != expected_local_bytes(256) * 8:
                raise RuntimeError('The M512 probe grew scratch beyond the fixed M256 tile budget')
            allocations[256].update(allocation['core_buffer_payload_bytes'])
            for name, raw, m, k, n in cases:
                packed = pack_iq2_tiles(raw, k, n)
                if pack_iq2_tiles(packed, k, n, inverse=True).tobytes() != raw:
                    raise AssertionError('Initial compressed-cache permutation is not lossless')
                row = {'fixture': name, 'M': m, 'K': k, 'N': n, 'IQ2_payload_bytes': len(raw),
                       'private_cache_bytes': packed.nbytes, 'private_cache_sha256': hashlib.sha256(packed.tobytes()).hexdigest(),
                       'variants': [], 'control': {'kind': 'SDK_prepacked_BFP', 'timing_rounds': []}}
                report['cases'].append(row)
                gemm = projection_gemm(m, k, n)
                row['upstream_tolerance'] = str(gemm.resolved().tolerance())
                build(gemm, name + '-SDK', row['control'])
                variants = []
                for rows in (64, 128, 256):
                    for mode in MODES:
                        op = (IQ2FusedProjection(M=m, K=k, N=n, lanes=8) if rows == 64 and mode == 'full'
                              else IQ2TiledProjection(M=m, K=k, N=n, rows=rows, mode=mode))
                        entry = {'rows': rows, 'mode': mode, 'is_projection': mode == 'full',
                                 'implementation': 'validated_M64' if rows == 64 and mode == 'full' else 'larger_tile_experiment',
                                 'schedule_payload': tiled_traffic(m, k, n, rows), 'timing_rounds': []}
                        if mode != 'full':
                            entry['expected_output'] = 'zeros; timing diagnostic, not a valid model projection'
                        row['variants'].append(entry)
                        built = build(op, name + '-M' + str(rows) + '-' + mode, entry)
                        a = local_allocation(built.image)
                        entry['local_allocation'] = a
                        if entry['argument_order'] != ['A', 'packed', 'C']:
                            raise RuntimeError('Unexpected IQ2 projection ABI')
                        if mode == 'full':
                            if a['total_declared_local_bytes'] != expected_local_bytes(rows) * 8:
                                raise RuntimeError('Full-mode local allocation disagrees with the declared budget')
                            allocations[rows].update(a['core_buffer_payload_bytes'])
                        variants.append((op, entry))
                for entry in row['variants']:
                    full = next(v for v in row['variants'] if v['rows'] == entry['rows'] and v['mode'] == 'full')
                    entry['local_allocation_matches_full_payload'] = (entry['local_allocation']['total_declared_local_bytes']
                                                                     == full['local_allocation']['total_declared_local_bytes'])
                prepared.append((name, raw, m, k, n, packed, row, gemm, variants))
            if any(len(counts) != 1 for counts in allocations.values()):
                raise RuntimeError('Full-mode core-local payload grew with tensor extent for a fixed tile')
            report['fixed_local_bytes_per_core'] = {str(rows): expected_local_bytes(rows) for rows in allocations}
            save()
            if not args.compile_only:
                order_rng = np.random.default_rng(report['benchmark_order_seed'])
                for name, raw, m, k, n, packed, row, gemm, variants in prepared:
                    weights = weights_from_ggml(raw, k, n, Oracle())
                    a = np.random.default_rng(42).standard_normal((m, k)).astype(bfloat16)
                    expected = gemm.reference(A=a, B=weights.T)
                    control, control_args = tensors(gemm, {'A': a, 'B': gemm.pack_b(weights.T)})
                    call(gemm, control_args)
                    control_c = control['C'].numpy().copy()
                    judge(gemm, a, weights, control_c, expected, row['control'])
                    row['control']['status'] = 'pass'
                    if name == 'asymmetric_synthetic':
                        probe_a = np.random.default_rng(43).standard_normal((512, k)).astype(bfloat16)
                        parts = []
                        for start in (0, 256):
                            cm, ca = tensors(gemm, {'A': probe_a[start:start + 256], 'B': gemm.pack_b(weights.T)})
                            call(gemm, ca)
                            parts.append(cm['C'].numpy().copy())
                        pm, pa = tensors(multi_tile_op, {'A': probe_a.view(np.uint16), 'packed': packed})
                        for _ in range(2):
                            call(multi_tile_op, pa)
                            exact(pm['C'].numpy(), np.concatenate(parts).view(np.uint16), report['multi_tile_probe'])
                        judge(gemm, probe_a, weights, pm['C'].numpy().view(bfloat16),
                              gemm.reference(A=probe_a, B=weights.T), report['multi_tile_probe'])
                        report['multi_tile_probe'].update(status='pass', SDK_control_bits_exact=True, repeated_calls_bits_exact=True)
                        save()
                    positions = np.arange(m) * 17 % k
                    onehot = np.zeros((m, k), bfloat16)
                    onehot[np.arange(m), positions] = 1
                    linear = bfp.encode(weights.astype(np.float32), rounding='floor')
                    probe_expected = bfp.decode(linear.reshape(n, k // 8 * 9))[:, positions].T.astype(bfloat16)
                    native = []
                    for op, entry in variants:
                        print('check', name, 'M' + str(entry['rows']), entry['mode'], flush=True)
                        mapping, operands = tensors(op, {'A': a.view(np.uint16), 'packed': packed})
                        call(op, operands)
                        produced = mapping['C'].numpy().copy()
                        if entry['is_projection']:
                            exact(produced, control_c.view(np.uint16), entry)
                            judge(gemm, a, weights, produced.view(bfloat16), expected, entry)
                            entry['SDK_control_bits_exact'] = True
                            probes = [('onehot', onehot, probe_expected), ('zeros', np.zeros_like(a), np.zeros((m, n), bfloat16))]
                        else:
                            exact(produced.view(bfloat16), np.zeros((m, n), bfloat16), entry)
                            # A different input must still yield the diagnostic's defined zero output.
                            probes = [('changed_input_zeros', onehot, np.zeros((m, n), bfloat16))]
                        for label, pa, pc in probes:
                            pm, po = tensors(op, {'A': pa.view(np.uint16), 'packed': packed})
                            call(op, po)
                            exact(pm['C'].numpy().view(bfloat16), pc, entry)
                            entry[label + '_exact_values'] = True
                        call(op, operands)
                        exact(mapping['C'].numpy(), produced, entry)
                        entry.update(status='projection_pass' if entry['is_projection'] else 'diagnostic_pass', repeated_calls_bits_exact=True)
                        native.append((op, entry, mapping, operands, produced))
                        save()
                    native.append((gemm, row['control'], control, control_args, control_c.view(np.uint16)))
                    for round_index in range(args.rounds):
                        order = order_rng.permutation(len(native)).tolist()
                        record = {'fixture': name, 'round': round_index, 'order': [], 'system_before': system_state()}
                        report['round_order'].append(record)
                        for index in order:
                            op, entry, mapping, operands, baseline = native[index]
                            label = ('SDK' if 'rows' not in entry else 'M' + str(entry['rows']) + '-' + entry['mode'])
                            record['order'].append(label)
                            print('benchmark', name, 'round', round_index, label, flush=True)
                            measured = run_iters(op, *operands, warmup=1, iters=args.iters)
                            report['hardware_dispatch'] = True
                            entry['timing_rounds'].append(timing_summary(measured, args.iters))
                            call(op, operands)
                            exact(mapping['C'].numpy().view(np.uint16), baseline, entry)
                            entry['timing_summary'] = summarize_rounds(entry['timing_rounds'])
                            save()
                        record['system_after'] = system_state()
                    row['status'] = 'pass'
        report['status'] = 'compile_pass' if args.compile_only else 'tiled_experiment_pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - started
        report['system_end'] = system_state()
        save()
        print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    main()
