#!/usr/bin/env python3
"""Compare repeated DDR reads of A with one bounded MemTile activation cache."""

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
from scripts.p3_fused_npu import local_allocation
from scripts.p3_reference import matrix_fixture, weights_from_ggml
from scripts.p3_tiled_npu import summarize_rounds, system_state


def audit_cache_pair(batched, cached, cache_bytes):
    """Changing the cache changes routing/control; keep the external MAC object exact."""
    result = {}
    for name, entry in [('batched', batched), ('cached', cached)]:
        directory = Path(entry['image']).parent
        ir = (directory / 'input_with_addresses.mlir').read_text()
        kernels = sorted(directory.glob('p33t_*.o'))
        if len(kernels) != 1:
            raise RuntimeError('Expected the one shared external decoder/MAC object')
        counts = {label: len(re.findall('aiex.dma_' + op + r'\b', ir)) for label, op in
                  [('configured', 'configure_task_for'), ('awaited', 'await_task'), ('freed', 'free_task')]}
        if set(counts.values()) != {17}:
            raise RuntimeError('All 17 shim tasks must be awaited and freed')
        mem_buffers = [b for b in entry['local_allocation']['buffers'] if b['tile'].endswith(',1')]
        if sum(b['bytes'] for b in mem_buffers) != (cache_bytes if name == 'cached' else 0):
            raise RuntimeError('Unexpected MemTile cache allocation')
        result[name] = {'kernel_object_sha256': hashlib.sha256(kernels[0].read_bytes()).hexdigest(),
                        'PDI_sha256': hashlib.sha256((directory / 'main.pdi').read_bytes()).hexdigest(),
                        'runtime_shim_tasks': counts, 'MemTile_cache_bytes': sum(b['bytes'] for b in mem_buffers),
                        'instructions_bytes': Path(entry['instructions']).stat().st_size}
    if result['batched']['kernel_object_sha256'] != result['cached']['kernel_object_sha256']:
        raise RuntimeError('The external arithmetic kernel changed in the residency experiment')
    result['external_arithmetic_object_identical'] = True
    result['routing_and_core_synchronization_changed'] = True
    return result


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
    from iq2.batched import batched_traffic
    from iq2.cached import cached_traffic
    from iq2.batched_operator import IQ2BatchedProjection
    from iq2.cached_operator import IQ2CachedProjection
    from iq2.oracle import Oracle
    from iq2.projection import projection_gemm
    from iq2.tiled import expected_local_bytes

    out = ROOT / 'artifacts/p3' / dt.datetime.now(dt.timezone.utc).strftime('cached-npu-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(out / 'sdk.log')], force=True)
    report = {'status': 'running', 'hardware_dispatch': False, 'runtime': 'hrx',
              'scope': 'isolated_prefill_A_residency_on_one_MemTile',
              'lanes': 8, 'work_tile_rows': 256, 'rounds': args.rounds, 'iters_per_round': args.iters,
              'diagnostics_are_projections': False,
              'diagnostic_limits': 'Transfer-only returns zeros, not a model projection. Disabled compute changes overlap/backpressure; mode differences are non-additive.',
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
        paths += [ROOT / name for name in ('scripts/p3_cached_npu.py', 'scripts/p3_cached_reference.py', 'scripts/p3_batched_npu.py', 'scripts/p3_batched_reference.py', 'scripts/p3_tiled_npu.py',
                  'scripts/p2_npu.py', 'scripts/p3_reference.py', 'scripts/p3_fused_npu.py')]
        sdk = ROOT / '.venv/lib/python3.14/site-packages'
        paths += [sdk / name for name in ('iron/operators/flm/gemm/op.py', 'aie/utils/bfp.py',
                  'aie/utils/benchmark.py', 'fastflow_sdk_compiler/include/aie_kernels/fused/mm_fused_mmul.h')]
        report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
        real, rk, rn, metadata = matrix_fixture(args.real_fixture)
        report['real_fixture'] = metadata
        cases = [('asymmetric_synthetic', random_blocks(128 * 512 // 256), 256, 512, 128),
                 ('real_gguf', real, 256, rk, rn)]
        prepared, allocations = [], set()
        with utils.set_current_device(NPU2()):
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
                for schedule, cls in [('batched', IQ2BatchedProjection), ('cached', IQ2CachedProjection)]:
                    for mode in ('full', 'transfer'):
                        op = cls(M=m, K=k, N=n, rows=256, mode=mode)
                        payload = (batched_traffic(m, k, n, 256) if schedule == 'batched'
                                   else cached_traffic(m, k, n, 256))
                        entry = {'rows': 256, 'schedule': schedule, 'mode': mode, 'is_projection': mode == 'full',
                                 'schedule_payload': payload, 'timing_rounds': []}
                        if mode != 'full':
                            entry['expected_output'] = 'zeros; timing diagnostic, not a valid model projection'
                        row['variants'].append(entry)
                        built = build(op, name + '-' + schedule + '-' + mode, entry)
                        allocation = local_allocation(built.image)
                        entry['local_allocation'] = allocation
                        if entry['argument_order'] != ['A', 'packed', 'C']:
                            raise RuntimeError('Unexpected IQ2 projection ABI')
                        expected_bytes = expected_local_bytes(256) * 8 + (m * k * 2 if schedule == 'cached' else 0)
                        if allocation['total_declared_local_bytes'] != expected_bytes:
                            raise RuntimeError('Local allocation changed beyond the validated M256 budget')
                        allocations.update(allocation['core_buffer_payload_bytes'])
                        variants.append((op, entry))
                row['schedule_audits'] = {}
                for mode in ('full', 'transfer'):
                    batched, cached = [next(v for v in row['variants'] if v['schedule'] == schedule and v['mode'] == mode)
                                        for schedule in ('batched', 'cached')]
                    row['schedule_audits'][mode] = audit_cache_pair(batched, cached, m * k * 2)
                prepared.append((name, raw, m, k, n, packed, row, gemm, variants))
            if len(allocations) != 1:
                raise RuntimeError('Full-mode core-local payload grew with tensor extent for a fixed tile')
            report['fixed_local_bytes_per_core'] = expected_local_bytes(256)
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
                    positions = np.arange(m) * 17 % k
                    onehot = np.zeros((m, k), bfloat16)
                    onehot[np.arange(m), positions] = 1
                    linear = bfp.encode(weights.astype(np.float32), rounding='floor')
                    probe_expected = bfp.decode(linear.reshape(n, k // 8 * 9))[:, positions].T.astype(bfloat16)
                    native = []
                    for op, entry in variants:
                        print('check', name, entry['schedule'], entry['mode'], flush=True)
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
                        if entry['is_projection']:
                            # A different tensor with all FP16 block scales zero
                            # must replace the previous weights even when A and
                            # the hardware image stay the same. Restore it below.
                            zero_scales = packed.copy().reshape(-1, 66)
                            zero_scales[:, :2] = 0
                            zm, zo = tensors(op, {'A': a.view(np.uint16), 'packed': zero_scales.reshape(-1)})
                            call(op, zo)
                            exact(zm['C'].numpy().view(bfloat16), np.zeros((m, n), bfloat16), entry)
                            entry['changed_IQ2_weights_zero_scales_exact'] = True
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
                            label = ('SDK' if 'rows' not in entry else entry['schedule'] + '-' + entry['mode'])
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
        report['status'] = 'compile_pass' if args.compile_only else 'cached_experiment_pass'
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
