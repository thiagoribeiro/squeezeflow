#!/usr/bin/env python3
"""Validate/benchmark a single-token IQ2 GEMV; this does not change the engine."""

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
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'),
                  OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as utils
from aie.iron.device import NPU2
from aie.utils.benchmark import preflight, run_iters
from iq2.fused import pack_iq2_tiles
from iq2.fast import pack_gemv_weights, decoder_stride
from iq2.gemv import gemv_reference, gemv_traffic, expected_gemv_local_bytes
from iq2.gemv_operator import IQ2GEMV, BF16GEMVControl
from iq2.oracle import Oracle
from scripts.p2_npu import buffer_arguments, timing_summary
from scripts.p3_decode_reference import fixtures, audit_decode
from scripts.p3_fused_npu import local_allocation
from scripts.p3_reference import weights_from_ggml
from scripts.p3_tiled_npu import summarize_rounds, system_state


def captured_activation(k):
    lock = json.loads((ROOT / 'toolchain-lock.json').read_text())
    result_path = ROOT / lock['validation']['p3_prefill_execution']
    evidence = json.loads(result_path.read_text())
    capture = result_path.parent / 'capture/A.u16'
    if (evidence['status'] != 'single_prefill_projection_integration_pass'
            or evidence['package']['K'] != k
            or hashlib.sha256(capture.read_bytes()).hexdigest() != evidence['capture_sha256']['A.u16']):
        raise ValueError('The real engine activation capture is not validated')
    rows = np.fromfile(capture, np.uint16).reshape(-1, k).view(bfloat16)
    return rows[0].copy(), {'capture': str(capture), 'sha256': evidence['capture_sha256']['A.u16'],
                             'row': 0, 'scope': 'real prefill activation used for isolated M=1; not captured decode input'}


def audit_compiled_schedule(image):
    text = (Path(image).parent / 'input_with_addresses.mlir').read_text()
    counts = {op: len(re.findall(r'aiex.dma_' + op + r'\b', text))
              for op in ('configure_task_for', 'await_task', 'free_task')}
    if set(counts.values()) != {17}:
        raise ValueError('Expected exactly 17 configured, awaited and freed DMA tasks')
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--profile', action='store_true', help='Add transfer/decode-only/MAC-only zero-output diagnostics')
    parser.add_argument('--compare-decoders', action='store_true', help='Compare unchanged, unrolled66 and aligned68 decoders')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--iters', type=int, default=10)
    args = parser.parse_args()
    if args.rounds < 2 or args.iters < 2:
        parser.error('Use at least two rounds and two timed calls per round')
    out = ROOT / 'artifacts/p3/decode' / dt.datetime.now(dt.timezone.utc).strftime('gemv-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(out / 'sdk.log')], force=True)
    report = {'status': 'running', 'hardware_dispatch': False, 'runtime': 'hrx',
              'scope': 'isolated_M1_IQ2_GEMV', 'engine_decode_integrated': False, 'full_IQ2_model': False,
              'profile_diagnostics': args.profile,
              'decoder_comparison': args.compare_decoders,
              'diagnostic_limits': 'Not projections; disabling work changes overlap/backpressure, so timings are non-additive. MAC-only uses zero local weights.',
              'native_ABI': ['A', 'packed', 'C'], 'weight_DDR_expansion': False,
              'arithmetic': 'IQ2 to BF16/RNE; BF16 dot, FP32 partial sums, BF16/RNE output; no BFP stage',
              'control': 'Independent SDK mv(row_major, vec_size=64) on the same IQ2-decoded BF16 weights',
              'limits': ['isolated operator; model decode remains Q4NX',
                         'BF16 expanded weights and capture are test controls, not native operands',
                         'native streams A repeatedly by N tile; control keeps full A on core',
                         'prefill activation capture is not a decode capture',
                         'no full-model RAM, tokens/s or quality claim'],
              'rounds': args.rounds, 'iters_per_round': args.iters,
              'timing_scope': 'HRX dispatch submit-to-completion; includes IQ2 decode, local MAC, DMA and runtime overhead',
              'benchmark_order_seed': 20261204, 'cases': [], 'system_start': system_state()}
    started = time.monotonic()

    def save():
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')

    def build(op, name, entry):
        print('compile', name, flush=True)
        log_path = out / (name + '-build.log')
        with log_path.open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            built = op.compile()
        entry.update(status='compiled', image=str(built.image), instructions=str(built.insts),
                     argument_order=[b.name for b in op.buffers],
                     image_sha256=hashlib.sha256(Path(built.image).read_bytes()).hexdigest(),
                     instructions_sha256=hashlib.sha256(Path(built.insts).read_bytes()).hexdigest(),
                     local_allocation=local_allocation(built.image), runtime_DMA_tasks=audit_compiled_schedule(built.image))
        save()

    def tensors(op, given):
        mapping = {b.name: (utils.DEFAULT_TENSOR_CLASS(given[b.name]) if b.name in given
                   else utils.DEFAULT_TENSOR_CLASS(b.host_shape, dtype=b.host_dtype)) for b in op.buffers}
        return mapping, buffer_arguments(op, mapping)

    def call(op, operands):
        op(*operands)
        report['hardware_dispatch'] = True

    def exact(actual, expected):
        try:
            np.testing.assert_array_equal(actual, expected)
        except AssertionError:
            np.save(out / 'failed-actual.npy', actual)
            np.save(out / 'failed-expected.npy', expected)
            raise

    try:
        if version('fastflow-sdk') != '0.1.0':
            raise RuntimeError('Requires pinned SDK 0.1.0')
        if utils.DEFAULT_TENSOR_CLASS.__module__ != 'aie.utils.hostruntime.hrxruntime.tensor':
            raise RuntimeError('Requires native HRX, refusing CPU runtime')
        if not args.compile_only and not Path('/dev/accel/accel0').is_char_device():
            raise RuntimeError('Run in the host terminal with /dev/accel/accel0')
        report['sdk_version'] = version('fastflow-sdk')
        report['decode_audit'] = audit_decode()
        paths = [ROOT / name for name in ('src/iq2/gemv.py', 'src/iq2/gemv_operator.py', 'src/iq2/gemv_tile.cc',
                 'src/iq2/kernel_source.py', 'src/iq2/kernel_grouped.cc', 'src/iq2/fused.py',
                 'src/iq2/fast.py', 'src/iq2/kernel_fast.cc',
                 'scripts/p3_decode_npu.py', 'scripts/p3_decode_reference.py', 'scripts/p2_npu.py',
                 'scripts/p3_fused_npu.py', 'scripts/p3_tiled_npu.py', 'scripts/p3_reference.py')]
        report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        if not args.compile_only:
            report['device'] = preflight().__dict__
        prepared = []
        with utils.set_current_device(NPU2()):
            for name, raw, k, n, provenance in fixtures():
                row = {'fixture': name, 'M': 1, 'K': k, 'N': n, 'provenance': provenance,
                       'raw_sha256': hashlib.sha256(raw).hexdigest(), 'IQ2_payload_bytes': len(raw),
                       'native_traffic': gemv_traffic(k, n),
                       'native': {'mode': 'full', 'is_projection': True},
                       'control': {'mode': 'SDK', 'is_projection': True}, 'checks': [], 'diagnostics': [], 'decoder_variants': []}
                report['cases'].append(row)
                native, control = IQ2GEMV(K=k, N=n), BF16GEMVControl(K=k, N=n)
                build(native, name + '-IQ2', row['native'])
                build(control, name + '-SDK', row['control'])
                row['upstream_tolerance'] = str(control.resolved().tolerance())
                if row['native']['argument_order'] != ['A', 'packed', 'C']:
                    raise ValueError('Unexpected expanded-weight buffer in native ABI')
                allocation = row['native']['local_allocation']
                if any(v + reserve != expected_gemv_local_bytes() for v, reserve in
                       zip(allocation['core_buffer_payload_bytes'], allocation['core_data_reserve_bytes'], strict=True)):
                    raise ValueError('Native per-core scratch changed or grew with K/N')
                diagnostics = []
                variants = []
                if args.compare_decoders:
                    for decoder in ('unrolled66', 'aligned68'):
                        stride = decoder_stride(decoder)
                        packed_candidate = pack_gemv_weights(raw, k, n, decoder)
                        if pack_gemv_weights(packed_candidate, k, n, decoder, inverse=True).tobytes() != raw:
                            raise ValueError('Candidate cache is not lossless')
                        op = IQ2GEMV(K=k, N=n, decoder=decoder)
                        entry = {'mode': 'full', 'label': decoder, 'decoder': decoder, 'is_projection': True,
                                 'record_stride': stride, 'private_cache_bytes': packed_candidate.nbytes,
                                 'private_cache_sha256': hashlib.sha256(packed_candidate).hexdigest(),
                                 'native_traffic': gemv_traffic(k, n, stride=stride), 'checks': []}
                        row['decoder_variants'].append(entry)
                        build(op, name + '-' + decoder, entry)
                        if entry['argument_order'] != ['A', 'packed', 'C']:
                            raise ValueError('Unexpected candidate ABI')
                        alloc = entry['local_allocation']
                        if any(v + reserve != expected_gemv_local_bytes(stride) for v, reserve in
                               zip(alloc['core_buffer_payload_bytes'], alloc['core_data_reserve_bytes'], strict=True)):
                            raise ValueError('Candidate local scratch differs from its declared tile budget')
                        variants.append((op, entry))
                if args.profile:
                    for mode in ('transfer', 'decode_only', 'mac_only'):
                        op = IQ2GEMV(K=k, N=n, mode=mode)
                        entry = {'mode': mode, 'is_projection': False, 'expected_output': 'zeros',
                                 'native_traffic': gemv_traffic(k, n)}
                        row['diagnostics'].append(entry)
                        build(op, name + '-' + mode, entry)
                        if entry['argument_order'] != row['native']['argument_order']:
                            raise ValueError('Diagnostic ABI differs from full projection')
                        diagnostics.append((op, entry))
                prepared.append((name, raw, k, n, row, native, control, diagnostics, variants))
            report['native_fixed_local_bytes_per_core'] = expected_gemv_local_bytes()
            save()
            if not args.compile_only:
                rng = np.random.default_rng(report['benchmark_order_seed'])
                for name, raw, k, n, row, native, control, diagnostics, variants in prepared:
                    print('correctness', name, flush=True)
                    w = weights_from_ggml(raw, k, n, Oracle())
                    packed = pack_iq2_tiles(raw, k, n)
                    a = np.random.default_rng(42).standard_normal(k).astype(bfloat16)
                    probes = [('random', a, raw, None)]
                    if name == 'real_Gemma_Q':
                        a, capture = captured_activation(k)
                        row['activation_provenance'] = capture
                        probes.append(('captured_prefill_row', a, raw, None))
                    probes.append(('zeros', np.zeros(k, bfloat16), raw, np.zeros(n, bfloat16)))
                    for pos in (0, 255, 256, k - 1):
                        onehot = np.zeros(k, bfloat16); onehot[pos] = 1
                        probes.append((f'onehot_{pos}', onehot, raw, w[:, pos]))
                    zero_scales = np.frombuffer(raw, np.uint8).copy().reshape(-1, 66)
                    zero_scales[:, :2] = 0
                    probes.append(('changed_IQ2_zero_scales', a, zero_scales.tobytes(), np.zeros(n, bfloat16)))
                    # Restore both operands after switching activations and compressed weights.
                    probes.append(('restore_original_weights_and_A', a, raw, None))
                    for label, pa, pr, known in probes:
                        pw = w if pr == raw else weights_from_ggml(pr, k, n, Oracle())
                        pp = packed if pr == raw else pack_iq2_tiles(pr, k, n)
                        nm, na = tensors(native, {'A': pa.view(np.uint16), 'packed': pp})
                        cm, ca = tensors(control, {'A': pa, 'W': pw})
                        call(control, ca); call(native, na)
                        produced, golden = nm['C'].numpy().copy(), cm['C'].numpy().copy()
                        exact(produced, golden.view(np.uint16))
                        verdicts = control.judge({'A': pa, 'W': pw}, {'C': produced.view(bfloat16)},
                                                 control.resolved().tolerance(), {'C': control.reference(A=pa, W=pw)})
                        if not all(bool(v) for v in verdicts.values()):
                            raise RuntimeError('Failed unchanged SDK GEMV numerical budget')
                        if known is not None:
                            exact(produced.view(bfloat16), known)
                        model = gemv_reference(pa, pw)
                        row['checks'].append({'probe': label, 'SDK_bits_exact': True,
                            'numerical_verdicts': {key: str(v) for key, v in verdicts.items()},
                            'known_values_exact': known is not None,
                            'host_lane_model_bit_mismatches': int(np.count_nonzero(produced != model.view(np.uint16)))})
                        for op, entry in variants:
                            pv = pack_gemv_weights(pr, k, n, op.decoder)
                            vm, va = tensors(op, {'A': pa.view(np.uint16), 'packed': pv})
                            call(op, va)
                            exact(vm['C'].numpy(), golden.view(np.uint16))
                            entry['checks'].append({'probe': label, 'SDK_bits_exact': True,
                                'host_lane_model_bit_mismatches': int(np.count_nonzero(vm['C'].numpy() != model.view(np.uint16)))})
                        save()
                    # Keep one set of tensors for all timed calls in this case.
                    nm, na = tensors(native, {'A': a.view(np.uint16), 'packed': packed})
                    cm, ca = tensors(control, {'A': a, 'W': w})
                    call(native, na); call(control, ca)
                    exact(nm['C'].numpy(), cm['C'].numpy().view(np.uint16))
                    baseline = nm['C'].numpy().copy()
                    np.savez(out / (name + '-capture.npz'), A=a.view(np.uint16), C=baseline)
                    entries = [(native, row['native'], nm, na, baseline),
                               (control, row['control'], cm, ca, baseline)]
                    for op, entry in variants:
                        vm, va = tensors(op, {'A': a.view(np.uint16), 'packed': pack_gemv_weights(raw, k, n, op.decoder)})
                        call(op, va)
                        exact(vm['C'].numpy(), baseline)
                        entry['status'] = 'projection_pass'
                        entries.append((op, entry, vm, va, baseline))
                    for op, entry in diagnostics:
                        for label, pa in [('original_A', a), ('changed_A', np.ones(k, bfloat16))]:
                            # Sentinel output proves the diagnostic writes every element.
                            dm, da = tensors(op, {'A': pa.view(np.uint16), 'packed': packed,
                                                  'C': np.full(n, 0x7fc0, np.uint16)})
                            call(op, da)
                            exact(dm['C'].numpy().view(bfloat16), np.zeros(n, bfloat16))
                            entry.setdefault('checks', []).append({'probe': label, 'zero_output_exact': True})
                        dm, da = tensors(op, {'A': a.view(np.uint16), 'packed': packed,
                                              'C': np.full(n, 0x7fc0, np.uint16)})
                        call(op, da)
                        exact(dm['C'].numpy().view(bfloat16), np.zeros(n, bfloat16))
                        entry['status'] = 'diagnostic_pass'
                        entries.append((op, entry, dm, da, dm['C'].numpy().copy()))
                    row['round_order'] = []
                    for round_index in range(args.rounds):
                        order = rng.permutation(len(entries)).tolist()
                        row['round_order'].append(order)
                        for index in order:
                            op, entry, mapping, operands, expected_bits = entries[index]
                            print('benchmark', name, 'round', round_index, entry.get('label', entry['mode']), flush=True)
                            measured = run_iters(op, *operands, warmup=1, iters=args.iters)
                            entry.setdefault('timing_rounds', []).append(timing_summary(measured, args.iters,
                                                                        k * n if entry['is_projection'] else None))
                            call(op, operands)
                            exact(mapping['C'].numpy().view(np.uint16), expected_bits)
                            entry['timing_summary'] = summarize_rounds(entry['timing_rounds'])
                            save()
                    row['status'] = 'isolated_GEMV_pass'
        report['status'] = 'compile_pass' if args.compile_only else 'isolated_M1_GEMV_pass'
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
