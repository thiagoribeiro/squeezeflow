#!/usr/bin/env python3
"""Diagnose an engine numerical rejection with a captured real layer, without changing its acceptance gates."""

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'),
                  OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts')]
import numpy as np
from ml_dtypes import bfloat16
import fastflow_sdk_compiler as compiler
import fastflow_sdk_fastflowlm as flm
import fastflow_sdk_runtime as runtime
from aie.utils import set_current_device
from aie.iron.device import NPU2
from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE
from iron.operators.flm.layer.op import DecodeLayer
from iron.operators.flm.gemma4_engine.build import write_generator
from p0_gemma_compare import compare_sample
from p35_engine_run import completed_steps, capture_manifest
from iq2.layer_checks import check_outputs, official_limits


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def engine_findings(directory):
    directory = Path(directory).resolve()
    a, b = [json.loads((directory / arm / 'result.json').read_text()) for arm in ('baseline', 'candidate')]
    if a['status'] != 'pass' or b['status'] != 'pass':
        raise ValueError('Both server runs must have completed before numerical diagnosis')
    for key in ('model', 'backend', 'context', 'seed', 'temperature', 'max_tokens', 'prompt', 'iterations'):
        if a[key] != b[key]: raise ValueError('Unmatched engine parameter: ' + key)
    identity = lambda r: {(x['path'], x['sha256']) for x in r['model_files']}
    if not identity(a) or identity(a) != identity(b): raise ValueError('Unmatched model weights')
    for i in range(11):
        name = f'request-{i:02d}.json'
        if json.loads((directory / 'baseline' / name).read_text()) != json.loads((directory / 'candidate' / name).read_text()):
            raise ValueError('Unmatched payload ' + name)
    comparisons = [compare_sample(x,y) for x,y in zip(a['samples'],b['samples'],strict=True)]
    if len(comparisons) != 10: raise ValueError('Require ten paired generations')
    samples = [b['warmup'], *b['samples']]
    minimum = sum(max(1, s['usage']['completion_tokens'] - 1) for s in samples)
    maximum = sum(s['usage']['completion_tokens'] for s in samples)
    completion = completed_steps((directory / 'candidate/server.log').read_text(), minimum, maximum)
    capture = capture_manifest(directory / 'capture', completion['first_context_len'])
    calibration = compare_sample(a['samples'][0], a['repeat_first'])
    return {'source_run': str(directory), 'hardware_dispatch': True, 'completion': completion,
            'capture': capture, 'calibration': calibration, 'paired_samples': comparisons,
            'all_generated_tokens_equal': all(r['tokens_equal'] for r in comparisons),
            'all_generated_text_equal': all(r['content_equal'] and r['reasoning_equal'] for r in comparisons),
            'top5_sets_equal_pairs': sum(r['top5_candidate_sets_equal'] for r in comparisons),
            'max_selected_logprob_diff': max(r['max_abs_selected_logprob_diff'] for r in comparisons),
            'max_common_top5_logprob_diff': max(r['max_abs_common_top5_logprob_diff'] for r in comparisons),
            'engine_acceptance': 'rejected; original numerical requirements remain unchanged'}


def bit_comparison(left, right):
    result = {}
    for name in ('x', 'kv'):
        a, b = (np.ascontiguousarray(row[name]).reshape(-1).view(np.uint16) for row in (left,right))
        if a.shape != b.shape: raise ValueError('Output shape mismatch: ' + name)
        indices = np.flatnonzero(a != b)
        result[name] = {'bits_equal': not indices.size, 'mismatched_elements': int(indices.size),
                        'elements': int(a.size), 'first_indices': indices[:8].tolist()}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Completed engine-bridge run containing the capture')
    parser.add_argument('--prepare-only', action='store_true', help='Analyze, compile and generate transactions without NPU dispatch')
    args = parser.parse_args(argv)
    source = args.run.resolve()
    out = ROOT / 'artifacts/p3/engine-bridge' / dt.datetime.now(dt.timezone.utc).strftime('diagnosis-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    report = {'status': 'preparing', 'hardware_dispatch': False, 'engine_IQ2_enabled': False,
              'engine_passthrough_accepted': False, 'performance_comparison_valid': False,
              'scope': 'one captured real layer-0 SWA decode input, three independent implementations',
              'limits': ['Layer replay cannot approve a full engine or later/global/skip layers.',
                         'No acceptance tolerance changes; no speed or memory claim.']}

    def save(): (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')

    def command(name, cmd):
        print(name, flush=True)
        log = out / (name + '.log')
        with log.open('w') as stream:
            result = subprocess.run(list(map(str,cmd)), cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=300)
        if result.returncode:
            raise RuntimeError(f'{name} failed; see {log}: ' + log.read_text(errors='replace')[-3000:])

    try:
        report['engine_findings'] = engine_findings(source)
        print('Paired generations analyzed; checking layer replay inputs', flush=True)
        capture = source / 'capture'
        build = json.loads((ROOT / 'artifacts/p3/engine-bridge/build.json').read_text())
        candidate = json.loads((source / 'candidate/result.json').read_text())
        if candidate['extension']['library_sha256'] != build['library_sha256']:
            raise ValueError('Current build no longer identifies the captured candidate; preserve/build a matching snapshot')
        # The replay uses the original mixed image/generator, not a silently rebuilt variant.
        mixed = build['operators']['swa']
        for path, digest in ((mixed['image'],mixed['image_sha256']), (mixed['header'],mixed['header_sha256'])):
            if sha(path) != digest: raise ValueError('Mixed replay artifact changed: ' + path)
        vendor_image = ROOT / 'artifacts/p0/gemma4-gemm-dequant/xclbins/Gemma4-E2B-IT-NPU2/layer.xclbin'
        if sha(vendor_image) != build['protected_after'][str(vendor_image.relative_to(ROOT))]:
            raise ValueError('Packaged layer image changed')
        print('compile stock IRON control (cached)', flush=True)
        with set_current_device(NPU2()):
            stock_op = DecodeLayer(geometry=FLM_GEMMA4_E2B_DECODE, layer_type='swa')
            with (out / 'stock-build.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                stock = stock_op.compile()
            write_generator(stock, out / 'p35_control_swa.h', 'p35_control_swa')
        sdk = flm.gemma4e_root()
        sdk_runtime = runtime.package_root()
        compiler_include = Path(compiler.__file__).parent / 'include'
        executable = out / 'replay-layer'
        dependencies = out / 'replay.d'
        command('compile-host', ['c++', '-std=c++20', '-O2', '-DFLM_USE_HRX=1', '-DVERBOSE=0', '-DDEBUG_LEVEL=0',
            '-MMD', '-MF', dependencies, '-include', ROOT / 'src/compat/p0_sdk_includes.hpp',
            '-I'+str(sdk / 'src/include'), '-I'+str(sdk / 'src/detail/gemma4e_npu'),
            '-I'+str(sdk_runtime / 'include/hrx'), '-I'+str(compiler_include),
            '-I'+str(out), '-I'+str(Path(mixed['header']).parent),
            ROOT / 'src/compat/p35_layer_diagnostic.cpp', sdk / 'src/detail/gemma4e_npu/gemma4e_npu_sequence.cpp',
            sdk_runtime / 'lib/libhrx.so.0', '-L'+str(flm.engine_lib_dir()), '-lq4_npu_eXpress',
            '-Wl,-rpath,'+str(sdk_runtime / 'lib'), '-Wl,-rpath,'+str(flm.engine_lib_dir()), '-o', executable])
        config = ROOT / 'artifacts/models/models/Gemma4-Open-E2B-IT-NPU2/config.json'
        command('prepare-transactions', [executable, 'prepare', config, capture, out])
        report['images'] = {name: {'path':str(path), 'sha256':sha(path)} for name,path in
                            [('vendor',vendor_image),('stock',stock.image),('mixed',mixed['image'])]}
        report['source_sha256'] = {str(path.relative_to(ROOT)):sha(path) for path in
            [ROOT / 'scripts/p35_diagnose.py', ROOT / 'src/compat/p35_layer_diagnostic.cpp', config,
             sdk / 'src/detail/gemma4e_npu/gemma4e_npu_sequence.cpp', sdk / 'src/detail/gemma4e_npu/gemma4e_npu_sequence.hpp',
             out / 'p35_control_swa.h', Path(mixed['header']), executable]}
        report['transactions'] = {name:sha(out / (name+'.bin')) for name in ('vendor','stock','mixed')}
        arrays = {name:np.fromfile(capture / filename,np.uint16).view(bfloat16) for name,filename in
                  [('x','x.u16'),('proj','proj.bin'),('rms','rms.u16'),('rope_rms','rope_rms.u16'),('kv','kv.u16')]}
        metadata = json.loads((capture / 'metadata.json').read_text())
        context,max_l = metadata['context_len'],metadata['max_l']
        expected_x,expected_kv = stock_op.reference(*(arrays[b.name] for b in stock_op.buffers), context,max_l)
        if not np.isfinite(expected_x[:1536].astype(np.float32)).all():
            raise ValueError('Captured real layer produces a nonfinite CPU reference')
        np.savez_compressed(out / 'cpu-reference.npz', x=expected_x.view(np.uint16), kv=expected_kv.view(np.uint16))
        report['official_CPU_reference_limits'] = official_limits()
        report['CPU_reference'] = {'finite':True, 'sha256':sha(out / 'cpu-reference.npz')}
        if args.prepare_only:
            report['status'] = 'prepared_without_NPU_dispatch'
            return
        if not Path('/dev/accel/accel0').is_char_device():
            raise RuntimeError('Run in the host terminal with /dev/accel/accel0; preparation completed')
        outputs = {}
        report['replays'] = {}
        for arm in ('vendor','stock','mixed'):
            for repeat in range(2):
                name = f'{arm}-{repeat}'
                destination = out / name
                command(name, [executable,'run',report['images'][arm]['path'],out / (arm+'.bin'),capture,destination])
                dispatch = json.loads((destination / 'dispatch.json').read_text())
                if dispatch['state'] != 4 or not dispatch['hardware_dispatch']: raise ValueError('Missing completed NPU dispatch')
                report['hardware_dispatch'] = True
                actual = {n:np.fromfile(destination / (n+'.u16'),np.uint16).view(bfloat16) for n in ('x','kv')}
                row = {'dispatch':dispatch,'output_sha256':{n:sha(destination / (n+'.u16')) for n in ('x','kv')}}
                try:
                    row['CPU_relative_L2'] = check_outputs(stock_op.dims,context,max_l,actual['x'],actual['kv'],expected_x,expected_kv)
                    row['official_CPU_gate'] = 'pass'
                except AssertionError as error:
                    row.update(official_CPU_gate='failed', CPU_error=str(error))
                if repeat == 0: outputs[arm] = actual
                else: row['repeat_bits'] = bit_comparison(outputs[arm],actual)
                report['replays'][name] = row
                save()
        report['stock_vs_mixed'] = bit_comparison(outputs['stock'],outputs['mixed'])
        report['vendor_vs_stock'] = bit_comparison(outputs['vendor'],outputs['stock'])
        report['vendor_vs_mixed'] = bit_comparison(outputs['vendor'],outputs['mixed'])
        report['status'] = 'layer_diagnosis_complete_engine_still_rejected'
        print('stock vs mixed:',report['stock_vs_mixed'],flush=True)
        print('vendor vs stock:',report['vendor_vs_stock'],flush=True)
    except BaseException as error:
        report.update(status='failed',error=str(error))
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        save()
        print('Evidence:',out / 'result.json',flush=True)


if __name__ == '__main__':
    main()
