#!/usr/bin/env python3
"""Exact decoder checks, repeated comparisons and fixed-output local streaming."""

import argparse
from dataclasses import asdict
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
sys.path.insert(0, str(ROOT / 'src'))


def round_order(keys, round_index):
    shift = (round_index // 2) % len(keys)
    order = keys[shift:] + keys[:shift]
    return order[::-1] if round_index % 2 else order


def buffer_arguments(operator, tensors):
    """Bind by operand name, then use the ABI order declared by IRON.

    Overriding an inherited Out may move it ahead of an inherited In.
    Host shape and dtype must match before any DMA is submitted.
    """
    import numpy as np
    operands = operator.buffers
    names = [b.name for b in operands]
    if len(names) != len(tensors) or set(names) != set(tensors):
        raise ValueError(f'Expected buffers {names}, received {list(tensors)}')
    arguments = []
    for operand in operands:
        tensor = tensors[operand.name]
        data = tensor.data
        if tuple(data.shape) != tuple(operand.host_shape) or np.dtype(data.dtype) != np.dtype(operand.host_dtype):
            raise ValueError(f'Buffer {operand.name} must have shape {operand.host_shape} '
                             f'and dtype {np.dtype(operand.host_dtype)}; received {data.shape}, {data.dtype}')
        arguments.append(tensor)
    return tuple(arguments)


def compiler_buffers(image):
    path = Path(image).parent / 'input_with_addresses.mlir'
    if not path.is_file():
        raise RuntimeError('Compiler buffer allocation evidence missing: ' + str(path))
    buffers = []
    for line in path.read_text().splitlines():
        if ' = aie.buffer(' in line:
            match = re.search(r'memref<(\d+)xu?i(8|16|32)>', line)
            if match is None:
                raise RuntimeError('Unexpected local buffer type: ' + line)
            count, width = map(int, match.groups())
            buffers.append({'ir': line.strip(), 'payload_bytes': count * width // 8})
    return {'ir': str(path), 'buffers': buffers,
            'declared_buffer_bytes': sum(b['payload_bytes'] for b in buffers)}


def timing_summary(result, iters, weights=None):
    """Require actual dispatch samples; an unresolved subtraction is not failure.

    Empty-dispatch calibration is an estimate from separate host-clock
    samples. In particular, zero/negative net time must never become an
    invented throughput, or prevent checking a kernel's output.
    """
    dispatch = result.dispatch
    if (dispatch is None or dispatch.n != iters
            or len(dispatch.samples_us) != iters
            or any(not math.isfinite(t) or t <= 0 for t in dispatch.samples_us)):
        raise RuntimeError('Missing or invalid NPU dispatch samples; refusing CPU-only timing')
    stats = {}
    for name in ('e2e', 'dispatch', 'dispatch_overhead', 'npu'):
        samples = getattr(result, name)
        if samples is not None:
            stats[name] = samples.as_dict()
            stats[name + '_samples_us'] = samples.samples_us
    # Retain this original field name for existing result readers as well.
    stats['empty_dispatch_samples_us'] = (
        result.dispatch_overhead.samples_us if result.dispatch_overhead is not None else [])
    stats['primary_timing'] = 'dispatch'
    overhead, net = result.dispatch_overhead, result.npu
    if overhead is None or net is None:
        status = 'unavailable'
    elif (overhead.n != iters or net.n != iters or len(net.samples_us) != iters
          or len(overhead.samples_us) != iters):
        status = 'incomplete'
    elif (any(not math.isfinite(t) or t <= 0 for t in overhead.samples_us)
          or any(not math.isfinite(t) for t in net.samples_us)):
        status = 'invalid'
    elif net.median_us <= 0:
        status = 'unresolved'
    else:
        status = 'positive_estimate'
    stats['calibration_status'] = status
    if weights is not None:
        stats['million_weights_per_s_dispatch'] = weights / dispatch.median_us
        if status == 'positive_estimate':
            stats['million_weights_per_s_calibrated'] = weights / net.median_us
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--stream-only', action='store_true', help='Run only local-stream diagnostics; no decoder benchmark claim')
    parser.add_argument('--real-fixture', type=Path)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--iters', type=int, default=10)
    args = parser.parse_args()
    if args.rounds < 2 or args.iters < 2:
        parser.error('Use at least two rounds and two measurements per round')
    import numpy as np
    import aie.utils as utils
    from aie.iron.device import NPU2
    from aie.utils.benchmark import run_iters, preflight
    from iq2.operator import IQ2Decode
    from iq2.stream import IQ2Stream
    from iq2.consumer import signature
    from iq2.fixtures import random_blocks, cartesian, finite_scales, scale_edges, real_fixture
    from iq2.reference import repack_soa, bf16_bits
    from iq2.oracle import Oracle

    out = ROOT / 'artifacts/p2' / dt.datetime.now(dt.timezone.utc).strftime('npu-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    report = {'status': 'running', 'hardware_dispatch': False, 'runtime': 'hrx',
              'scope': 'local_stream_only' if args.stream_only else 'full_P2',
              'timing_basis': 'Primary: actual HRX dispatch submit-to-completion on host clock, including overhead. Optional: SDK empty-dispatch subtraction; not on-chip cycles.',
              'rounds': args.rounds, 'iters_per_round': args.iters,
              'correctness': [], 'benchmarks': [], 'streaming': []}
    start = time.monotonic()

    def save():
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')

    def prepare(cls, raw, layout, variant, expected, entry):
        packed = raw if layout == 'ggml66' else repack_soa(raw)
        operator = cls(nblocks=len(raw) // 66, weight_layout=layout, variant=variant)
        entry.update(layout=layout, variant=variant, blocks=operator.nblocks,
                     input_bytes=len(packed), output_bytes=expected.nbytes, status='building')
        built = operator.compile()
        entry.update(image=str(built.image), instructions=str(built.insts),
                     allocation=compiler_buffers(built.image), status='compiled')
        if args.compile_only:
            return None
        inputs = utils.DEFAULT_TENSOR_CLASS(np.frombuffer(packed, np.uint8))
        outputs = utils.DEFAULT_TENSOR_CLASS(expected.shape, dtype=expected.dtype)
        call_args = buffer_arguments(operator, {'packed': inputs, 'output': outputs})
        entry['argument_order'] = [b.name for b in operator.buffers]

        def check():
            operator(*call_args)
            report['hardware_dispatch'] = True
            actual = outputs.numpy()
            try:
                np.testing.assert_array_equal(actual, expected)
            except AssertionError:
                entry.update(status='failed', actual=actual.reshape(-1)[:16].tolist(),
                             expected=expected.reshape(-1)[:16].tolist())
                raise

        check()
        entry['correctness'] = 'bitwise_pass'

        def measure(iters):
            check()
            result = run_iters(operator, *call_args, warmup=1, iters=iters)
            check()  # includes reinitialization of the local consumer after timed calls
            return timing_summary(result, iters,
                                  None if variant == 'transfer' else operator.nblocks * 256)

        entry['status'] = 'pass'
        return measure

    try:
        if not args.compile_only and not Path('/dev/accel/accel0').is_char_device():
            raise RuntimeError('Run in the host terminal; /dev/accel/accel0 is not exposed here')
        if utils.DEFAULT_TENSOR_CLASS.__module__ != 'aie.utils.hostruntime.hrxruntime.tensor':
            raise RuntimeError('Expected the native HRX runtime')
        if not args.compile_only:
            report['device'] = asdict(preflight())
        oracle = Oracle()
        real = real_fixture(args.real_fixture) if args.real_fixture else None
        if args.real_fixture:
            report['real_fixture'] = json.loads((args.real_fixture / 'provenance.json').read_text())
        report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted((ROOT / 'src/iq2').glob('*')) if p.suffix in ('.cc', '.py')}
        report['source_sha256']['scripts/p2_npu.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        with utils.set_current_device(NPU2()):
            cases = [] if args.stream_only else [('first_tile', random_blocks(4)), ('tile_boundary', random_blocks(12)),
                     ('scale_edges', scale_edges()), ('streamed_tiles', random_blocks(256)),
                     ('grid_sign_subscale_coverage', cartesian()), ('all_finite_scales', finite_scales())]
            if real is not None and not args.stream_only:
                cases.append(('real_gguf', real))
            for name, raw in cases:
                expected = bf16_bits(oracle(raw))
                for layout in ('ggml66', 'soa74'):
                    for variant in ('scalar', 'grouped', 'vector'):
                        entry = {'fixture': name}
                        report['correctness'].append(entry)
                        print('correctness', name, layout, variant, flush=True)
                        # Correctness does not require a single-sample latency
                        # estimate. Repeated measurements belong to benchmarks.
                        prepare(IQ2Decode, raw, layout, variant, expected, entry)
                        save()

            # Same buffers and input bytes for each variant; all images compile
            # before measurement. Each round reverses/rotates measurement order.
            bench_cases = [] if args.stream_only else [('streamed_tiles', random_blocks(256))]
            if not args.stream_only and real is not None and len(real) >= 256 * 66:
                bench_cases.append(('real_gguf', real))
            elif not args.stream_only:
                bench_cases.append(('long_synthetic', random_blocks(4096)))
            for name, raw in bench_cases:
                golden = bf16_bits(oracle(raw))
                prepared = {}
                for variant in ('scalar', 'grouped', 'vector', 'transfer'):
                    for layout in ('ggml66', 'soa74'):
                        key = variant + '/' + layout
                        expected = np.zeros_like(golden) if variant == 'transfer' else golden
                        entry = {'fixture': name, 'control': variant == 'transfer', 'round_results': []}
                        report['benchmarks'].append(entry)
                        measure = prepare(IQ2Decode, raw, layout, variant, expected, entry)
                        prepared[key] = (entry, measure)
                for round_index in range(args.rounds if not args.compile_only else 0):
                    order = round_order(list(prepared), round_index)
                    for position, key in enumerate(order):
                        entry, measure = prepared[key]
                        print('benchmark', name, 'round', round_index, key, flush=True)
                        stats = measure(args.iters)
                        entry['round_results'].append({'round': round_index, 'order': position, **stats})
                        save()
                del prepared

            stream_cases = [('first_tile', random_blocks(4)), ('tile_boundary', random_blocks(12)),
                            ('streamed_tiles', random_blocks(256)),
                            ('long_synthetic', random_blocks(4096))]
            if real is not None:
                stream_cases.append(('real_gguf', real))
            for name, raw in stream_cases:
                expected = signature(bf16_bits(oracle(raw)))
                for layout in ('ggml66', 'soa74'):
                    entry = {'fixture': name, 'cores': 2, 'consumer': 'weighted diagnostic checksum',
                             'full_output_equality': 'not provided by checksum; use standalone decoder correctness results',
                             'external_bf16_output_bytes': 0, 'summary_bytes': 32}
                    report['streaming'].append(entry)
                    print('local stream', name, layout, flush=True)
                    measure = prepare(IQ2Stream, raw, layout, 'vector', expected, entry)
                    if measure:
                        entry['timing'] = measure(args.iters)
                    save()
            for layout in ('ggml66', 'soa74'):
                allocations = [e['allocation']['declared_buffer_bytes'] for e in report['streaming'] if e['layout'] == layout]
                if len(set(allocations)) != 1:
                    raise RuntimeError('Local buffer allocation grew with stream length')
        report['status'] = 'compile_pass' if args.compile_only else ('stream_pass' if args.stream_only else 'pass')
        report['real_throughput_fixture'] = not args.stream_only and real is not None and len(real) >= 256 * 66
        report['calibration_status_counts'] = {}
        timings = [r for e in report['benchmarks'] for r in e['round_results']]
        timings += [e['timing'] for e in report['streaming'] if 'timing' in e]
        for timing in timings:
            status = timing['calibration_status']
            report['calibration_status_counts'][status] = report['calibration_status_counts'].get(status, 0) + 1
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
