#!/usr/bin/env python3
"""Validate an entire fused SWA layer with framed IQ2 Q; no server integration."""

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
import traceback

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'), OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from aie.iron.device import NPU2
from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE
import aie.utils as utils
from aie.utils.benchmark import preflight
from iron.operators.flm.layer.op import DecodeLayer
from iron.operators.flm.layer import design as sdk_design, reference as sdk_reference
from iq2.layer_operator import IQ2DecodeLayer
from iq2.layer_reference import inputs as generate_hybrid
from iq2.layer_frames import pack_layer_q, unpack_layer_q, SCRATCH_BYTES
from iq2.layer_checks import official_limits, check_outputs
from scripts.p2_npu import buffer_arguments
from scripts.p3_decode_reference import fixtures


def compiled_contract(image, *, mixed):
    path = Path(image).parent / 'input_with_addresses.mlir'
    text = path.read_text()
    calls = len(re.findall(r'func.call @\w+_proj_accumulate_mixed\(', text))
    scratch = len(re.findall(r'aie.buffer\([^\n]+sym_name = "sums_proj_[^"]+"[^\n]+memref<13120xui8>', text))
    # Sixteen projection cores, four static stages (qkv/o/up-gate/down) each.
    if mixed and (calls, scratch) != (16 * 4, 16):
        raise ValueError(f'Expected 64 mixed stage call sites and sixteen scratch buffers, got {calls}/{scratch}')
    if not mixed and calls:
        raise ValueError('SDK control unexpectedly contains mixed IQ2 calls')
    return {'IR': str(path), 'IR_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'mixed_projection_call_sites': calls, 'mixed_scratch_buffers': scratch,
            'scratch_bytes_per_projection_core': SCRATCH_BYTES if mixed else 768,
            'whole_layer_core_count': len(re.findall(r'aie.core\(', text)),
            'limits': 'Scratch counts only; not total local memory, stack, code, alignment or runtime allocations'}


def padded_inputs(op, inputs):
    arrays = {}
    for operand, source in zip(op.buffers, inputs, strict=True):
        array = np.zeros(operand.host_shape, dtype=operand.host_dtype)
        src = np.ascontiguousarray(source).reshape(-1).view(np.uint8)
        target = array.view(np.uint8).reshape(-1)
        if src.size > target.size:
            raise ValueError('Input exceeds the declared layer buffer: ' + operand.name)
        target[:src.size] = src
        arrays[operand.name] = array
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only', action='store_true')
    args = parser.parse_args()
    out = ROOT / 'artifacts/p3/layer' / dt.datetime.now(dt.timezone.utc).strftime('fused-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(out / 'sdk.log')], force=True)
    report = {'status': 'preparing', 'hardware_dispatch': False,
              'scope': 'isolated_whole_fused_E2B_SWA_layer_with_real_Gemma_IQ2_Q_and_synthetic_other_weights',
              'engine_decode_integrated': False, 'full_IQ2_model': False, 'performance_comparison_valid': False,
              'weight_format': 'explicit IQ2-Q tag in original 5120-byte transport frames; Q4NX elsewhere',
              'limits': ['correctness bridge retains Q4NX-sized frames and all original layer buffers',
                         'no compact-layer RAM saving or tokens/s claim',
                         'real Gemma IQ2 Q; remaining layer inputs/weights synthetic with attention needles',
                         'SWA non-skip only; not an engine/runlist acceptance test'],
              'builds': {}, 'cases': []}

    def save():
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')

    def compile_op(name, op):
        print('compile', name, flush=True)
        with (out / (name + '-build.log')).open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            built = op.compile()
        report['builds'][name] = {'image': str(built.image), 'image_sha256': hashlib.sha256(Path(built.image).read_bytes()).hexdigest(),
                                 'instructions': None, 'dynamic_parameters': ['context_len', 'max_l'],
                                 'argument_order': [b.name for b in op.buffers],
                                 'compiled_contract': compiled_contract(built.image, mixed=name == 'mixed')}
        if report['builds'][name]['argument_order'] != ['x', 'proj', 'rms', 'rope_rms', 'kv']:
            raise ValueError('Unexpected layer ABI')
        save()

    def run(label, op, arrays, context, entry):
        print('check context', context, label, flush=True)
        # Raw byte copy preserves the IQ2 tag's BF16 NaN bit patterns in proj.
        mapping = {}
        for operand in op.buffers:
            tensor = utils.DEFAULT_TENSOR_CLASS(operand.host_shape, dtype=operand.host_dtype)
            tensor.numpy_view().reshape(-1).view(np.uint8)[:] = arrays[operand.name].view(np.uint8).reshape(-1)
            mapping[operand.name] = tensor
        operands = buffer_arguments(op, mapping)
        op(*operands, context_len=context, max_l=1024)
        report['hardware_dispatch'] = True
        actual_x, actual_kv = mapping['x'].numpy().copy(), mapping['kv'].numpy().copy()
        expected_x, expected_kv = op.reference(*(arrays[b.name] for b in op.buffers), context, 1024)
        try:
            errors = check_outputs(op.dims, context, 1024, actual_x, actual_kv, expected_x, expected_kv)
        except BaseException:
            np.savez_compressed(out / 'failed-outputs.npz', x=actual_x, expected_x=expected_x,
                                kv_active=actual_kv[:262144], expected_kv_active=expected_kv[:262144])
            raise
        entry['checks'].append({'probe': label, 'relative_L2': errors,
                                 'x_tail_and_other_KV_rows_exact': True, 'status': 'pass'})
        save()
        return actual_x, actual_kv

    try:
        if version('fastflow-sdk') != '0.1.0':
            raise RuntimeError('Requires pinned SDK 0.1.0')
        if utils.DEFAULT_TENSOR_CLASS.__module__ != 'aie.utils.hostruntime.hrxruntime.tensor':
            raise RuntimeError('Requires native HRX, refusing CPU execution')
        if not args.compile_only and not Path('/dev/accel/accel0').is_char_device():
            raise RuntimeError('Run in the host terminal with /dev/accel/accel0')
        report['sdk_version'] = version('fastflow-sdk')
        report['official_limits'] = official_limits()
        paths = list((ROOT / 'src/iq2').glob('layer_*.py')) + [ROOT / 'src/iq2/layer_projection.cc']
        paths += [ROOT / name for name in ('src/iq2/fast.py', 'src/iq2/kernel_fast.cc', 'src/iq2/gemv.py',
                   'src/iq2/gemv_tile.cc', 'src/iq2/kernel_source.py', 'scripts/p3_layer_reference.py', 'scripts/p3_layer_npu.py')]
        import fastflow_sdk_compiler as compiler
        include = Path(compiler.__file__).parent / 'include/aie_kernels'
        paths += [Path(sdk_design.__file__), Path(sdk_reference.__file__),
                  include / 'flm_gemma4/decode_proj_main.cc', include / 'flm_gemma4/q4nx.h',
                  include / 'flm_gemma4/utils.h', include / 'common/row_sums.h']
        report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        raw = fixtures()[1][1]
        report['IQ2_Q_raw_sha256'] = hashlib.sha256(raw).hexdigest()
        if not args.compile_only:
            report['device'] = preflight().__dict__
        with utils.set_current_device(NPU2()):
            stock = DecodeLayer(geometry=FLM_GEMMA4_E2B_DECODE, layer_type='swa')
            mixed = IQ2DecodeLayer(geometry=FLM_GEMMA4_E2B_DECODE, layer_type='swa')
            compile_op('SDK', stock)
            compile_op('mixed', mixed)
            if not args.compile_only:
                for context in (37, 511, 512, 700):
                    row = {'context_len': context, 'layer_type': 'swa', 'checks': []}
                    report['cases'].append(row)
                    case, original_proj = generate_hybrid(mixed.dims, context, 1024, raw, seed=context)
                    assert unpack_layer_q(case[1], mixed.dims) == raw
                    original = padded_inputs(stock, (case[0], original_proj, *case[2:]))
                    iq2 = padded_inputs(mixed, case)
                    original_x, original_kv = run('SDK_Q4NX', stock, original, context, row)
                    px, pkv = run('mixed_passthrough_Q4NX', mixed, original, context, row)
                    np.testing.assert_array_equal(px.view(np.uint16), original_x.view(np.uint16))
                    np.testing.assert_array_equal(pkv.view(np.uint16), original_kv.view(np.uint16))
                    row['Q4NX_passthrough_bits_exact'] = True
                    del px, pkv
                    ix, ikv = run('real_IQ2_Q', mixed, iq2, context, row)
                    np.testing.assert_array_equal(ikv.view(np.uint16), original_kv.view(np.uint16))
                    if np.array_equal(ix[:1536].view(np.uint16), original_x[:1536].view(np.uint16)):
                        raise AssertionError('Native layer output is insensitive to replacing Q')
                    row['KV_bits_unchanged_when_Q_changes'] = True
                    zero_raw = np.frombuffer(raw, np.uint8).copy().reshape(-1, 66); zero_raw[:, :2] = 0
                    zero = dict(iq2)
                    zero['proj'] = pack_layer_q(iq2['proj'].view(np.uint8), zero_raw.tobytes(), mixed.dims).view(iq2['proj'].dtype)
                    zx, zkv = run('zero_IQ2_Q', mixed, zero, context, row)
                    np.testing.assert_array_equal(zkv.view(np.uint16), ikv.view(np.uint16))
                    if np.array_equal(zx[:1536].view(np.uint16), ix[:1536].view(np.uint16)):
                        raise AssertionError('Native layer output is insensitive to zeroing IQ2 Q')
                    rx, rkv = run('restore_IQ2_Q', mixed, iq2, context, row)
                    np.testing.assert_array_equal(rx.view(np.uint16), ix.view(np.uint16))
                    np.testing.assert_array_equal(rkv.view(np.uint16), ikv.view(np.uint16))
                    row.update(status='fused_layer_pass', zero_Q_changes_output=True, restore_bits_exact=True)
                    capture = out / f'context-{context}.npz'
                    np.savez_compressed(capture, x=ix.view(np.uint16), kv_active=ikv[:262144].view(np.uint16))
                    row['capture_sha256'] = hashlib.sha256(capture.read_bytes()).hexdigest()
                    save()
                    del original, iq2, zero, original_x, original_kv, ix, ikv, zx, zkv, rx, rkv
        report['status'] = 'compile_pass' if args.compile_only else 'isolated_fused_IQ2_Q_layer_pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        save()
        print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    main()
