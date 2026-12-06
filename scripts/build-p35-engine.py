#!/usr/bin/env python3
"""Build an extension-owned mixed decode array with Q4NX passthrough first."""

import argparse
import contextlib
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
ROOT = Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'), OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from aie.utils import set_current_device
from aie.iron.device import NPU2
from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE
from iron.operators.flm.layer.design import LayerType
from iron.operators.flm.layer.op import DecodeLayer
from iron.operators.flm.layer import design as layer_design
from iron.operators.flm.gemma4_engine import build as generator_build
from iron.operators.flm.gemma4_engine.build import write_generator
from iq2.layer_operator import IQ2DecodeLayer
from iq2.engine_trace import instrument_engine
import fastflow_sdk_compiler as compiler
import fastflow_sdk_fastflowlm as flm
import fastflow_sdk_runtime as runtime


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_rms_evidence(path, root=ROOT):
    proof = json.loads(Path(path).read_text())
    if (proof.get('status') != 'RMS_expression_layer_capture_pass' or proof.get('hardware_dispatch') is not True
            or proof.get('input_norm_bits_equal_CPU') is not True
            or proof.get('full_layer_x_and_KV_bits_equal_CPU_and_vendor') is not True or proof.get('repeats') != 2):
        raise ValueError('RMS expression requires the completed native capture validation')
    for name,digest in proof['source_sha256'].items():
        if sha(root / name) != digest: raise ValueError('Validated RMS source changed: ' + name)
    return proof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--shadow-diagnostic', action='store_true', help='Build a separate private-buffer layer/runlist diagnostic')
    modes.add_argument('--rms-expression', action='store_true', help='Build a separate engine using the capture-validated RMS expression')
    modes.add_argument('--rms-shadow', action='store_true', help='Diagnose the corrected RMS engine against the original layers')
    args = parser.parse_args(argv)
    args.rms_expression = args.rms_expression or args.rms_shadow
    args.shadow_diagnostic = args.shadow_diagnostic or args.rms_shadow
    out = ROOT / ('artifacts/p3/engine-rms-shadow' if args.rms_shadow else
                  'artifacts/p3/engine-rms' if args.rms_expression else
                  'artifacts/p3/engine-shadow' if args.shadow_diagnostic else 'artifacts/p3/engine-bridge')
    out.mkdir(parents=True, exist_ok=True)
    baseline = ROOT / 'artifacts/p0/gemma4-gemm-dequant'
    base_assets = baseline / 'xclbins/Gemma4-E2B-IT-NPU2'
    cache = baseline / 'engine'
    assets, gen, trace, bundle = [out / name for name in ('assets/Gemma4-E2B-IT-NPU2', 'gen', 'trace', 'bundle')]
    protected = [cache / 'bundle/lib/libgemma4e_open_extension.so', base_assets / 'layer.xclbin',
                 ROOT / 'artifacts/p3/prefill/bundle/lib/libgemma4e_open_extension.so']
    if args.shadow_diagnostic or args.rms_expression:
        protected += [ROOT / 'artifacts/p3/engine-bridge/bundle/lib/libgemma4e_open_extension.so',
                      ROOT / 'artifacts/p3/engine-bridge/bundle/xclbins/Gemma4-E2B-IT-NPU2/layer.xclbin']
    if args.rms_expression:
        protected += [ROOT / 'artifacts/p3/engine-shadow/bundle/lib/libgemma4e_open_extension.so',
                      ROOT / 'artifacts/p3/engine-shadow/bundle/xclbins/Gemma4-E2B-IT-NPU2/layer.xclbin']
    if args.rms_shadow:
        protected += [ROOT / 'artifacts/p3/engine-rms/bundle/lib/libgemma4e_open_extension.so',
                      ROOT / 'artifacts/p3/engine-rms/bundle/xclbins/Gemma4-E2B-IT-NPU2/layer.xclbin']
    before = {str(path.relative_to(ROOT)): sha(path) for path in protected}
    report = {'status': 'building', 'hardware_dispatch': False, 'mode': 'Q4NX_passthrough',
              'scope': 'decode_array_and_generated_sequences_in_real_engine_before_IQ2_weight_injection',
            'bundle': str(bundle), 'operators': {}, 'stages': {}, 'protected_before': before,
            'shadow_diagnostic': args.shadow_diagnostic, 'rms_variant': 'expression' if args.rms_expression else 'sdk'}

    def save():
        (out / 'build.json').write_text(json.dumps(report, indent=2) + '\n')

    def stage(name, cmd, timeout):
        logpath = out / (name + '.log')
        print(name, 'log:', logpath, flush=True)
        with logpath.open('w') as log:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        report['stages'][name] = {'exit_code': result.returncode, 'log': str(logpath)}
        save()
        if result.returncode:
            lines = logpath.read_text(errors='replace').splitlines()
            errors = [x for x in lines if 'error:' in x or 'undefined reference' in x or 'Error' in x]
            raise RuntimeError(name + ' failed: ' + '\n'.join((errors or lines)[-8:]))

    env = dict(os.environ, CARGO_HOME=str(ROOT / 'artifacts/cargo'), FLM_DISABLE_UPDATE_CHECK='1')
    try:
        if version('fastflow-sdk') != '0.1.0':
            raise RuntimeError('Requires pinned SDK 0.1.0')
        operator_type = IQ2DecodeLayer
        if args.rms_expression:
            proof = validate_rms_evidence(ROOT / 'artifacts/p3/rms-boundary/decision.json')
            report['rms_validation'] = proof
            from iq2.rms_boundary import ExperimentalRMSLayer
            operator_type = ExperimentalRMSLayer
        for path in (assets, gen, trace): path.mkdir(parents=True, exist_ok=True)
        for path in base_assets.iterdir():
            if path.name in ('layer.xclbin', 'iron'): continue
            dest = assets / path.name
            if not dest.exists(): dest.symlink_to(path.resolve(), target_is_directory=path.is_dir())
        (assets / 'iron').mkdir(exist_ok=True)
        for path in (base_assets / 'iron').iterdir():
            dest = assets / 'iron' / path.name
            if not dest.exists(): dest.symlink_to(path.resolve(), target_is_directory=path.is_dir())
        images = set()
        with set_current_device(NPU2()):
            for kind in LayerType:
                print('compile decode', kind, flush=True)
                op = operator_type(geometry=FLM_GEMMA4_E2B_DECODE, layer_type=kind)
                with (out / f'{kind}-build.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    built = op.compile()
                images.add(str(built.image))
                header = gen / f'p35_layer_{kind}.h'
                temporary = gen / f'.p35_layer_{kind}.tmp.h'
                write_generator(built, temporary, f'p35_layer_{kind}')
                if not header.is_file() or header.read_bytes() != temporary.read_bytes():
                    temporary.replace(header)
                else:
                    temporary.unlink()
                report['operators'][str(kind)] = {'image': str(built.image), 'image_sha256': sha(Path(built.image)),
                                                  'header': str(header), 'header_sha256': sha(header),
                                                  'argument_order': [b.name for b in op.buffers]}
                save()
            if args.shadow_diagnostic:
                report['stock_operators'] = {}
                stock_images = set()
                for kind in LayerType:
                    print('compile shadow stock', kind, flush=True)
                    op = DecodeLayer(geometry=FLM_GEMMA4_E2B_DECODE, layer_type=kind)
                    with (out / f'stock-{kind}-build.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        built = op.compile()
                    stock_images.add(str(built.image))
                    header = gen / f'p35_shadow_stock_{kind}.h'
                    temporary = gen / f'.p35_shadow_stock_{kind}.tmp.h'
                    write_generator(built, temporary, f'p35_shadow_stock_{kind}')
                    if not header.is_file() or header.read_bytes() != temporary.read_bytes(): temporary.replace(header)
                    else: temporary.unlink()
                    report['stock_operators'][str(kind)] = {'image':str(built.image), 'image_sha256':sha(Path(built.image)),
                                                          'header':str(header), 'header_sha256':sha(header)}
                if len(stock_images) != 1: raise ValueError('Stock controls must share one array')
                shutil.copyfile(stock_images.pop(), assets / 'shadow_stock.xclbin')
                shutil.copyfile(base_assets / 'layer.xclbin', assets / 'shadow_vendor.xclbin')
        if len(images) != 1:
            raise ValueError('The four layer types must share exactly one hardware configuration')
        if args.rms_expression and any(row['image_sha256'] != proof['validated_image_sha256'] for row in report['operators'].values()):
            raise ValueError('Engine array differs from the RMS image validated on the captured layer')
        dest = assets / 'layer.xclbin'
        if dest.is_symlink(): dest.unlink()
        shutil.copyfile(images.pop(), dest)
        original = flm.gemma4e_root() / 'src/detail/gemma4e_npu/gemma4e_npu.cpp'
        copied = trace / 'gemma4e_npu.cpp'
        instrumented = instrument_engine(original.read_text())
        if not copied.is_file() or copied.read_text() != instrumented:
            copied.write_text(instrumented)
        includes = [ROOT / 'src/compat', gen,
                    ROOT / 'artifacts/upstream-sources/FastFlow-SDK/examples/iron/gemma4_gemm_dequant',
                    Path(compiler.__file__).parent / 'include']
        stage('configure', ['cmake', '-S', str(flm.gemma4e_root()), '-B', str(cache), '-G', 'Ninja',
              '-DCMAKE_BUILD_TYPE=Release', '-DFASTFLOW_SDK_ROOT=' + str(runtime.package_root()),
              '-DFLM_ENGINE_LIB_DIR=' + str(flm.engine_lib_dir()), '-DFLM_IRON_INCLUDE_DIRS=' + ';'.join(map(str, includes)),
              '-DFLM_EXTENSION_ENGINE_HEADER=' + ('p35_engine_rms_shadow_overrides.hpp' if args.rms_shadow else
                                                   'p35_engine_shadow_overrides.hpp' if args.shadow_diagnostic else 'p35_engine_overrides.hpp'),
              '-DFLM_OVERRIDE_FLAGS=-include "' + str(ROOT / 'src/compat/p0_sdk_includes.hpp') + '"',
              '-DFLM_EXTENSION_BUNDLE_DIR=' + str(bundle), '-DFLM_GEMMA4_XCLBIN_DIR=' + str(assets),
              '-DCMAKE_PROJECT_INCLUDE=' + str(ROOT / 'src/compat/p35_engine_source.cmake'),
              '-DP35_TRACE_CPP=' + str(copied)], 180)
        stage('extension', ['cmake', '--build', str(cache), '--parallel', '2'], 1800)
        library = bundle / 'lib/libgemma4e_open_extension.so'
        staged_image = bundle / 'xclbins/Gemma4-E2B-IT-NPU2/layer.xclbin'
        if sha(staged_image) != sha(assets / 'layer.xclbin'):
            raise ValueError('Bundle decode image differs from the generated sequence family')
        after = {str(path.relative_to(ROOT)): sha(path) for path in protected}
        if after != before:
            raise ValueError('A protected P0/prefill artifact changed')
        paths = [ROOT / name for name in ('src/compat/p35_engine_overrides.hpp', 'src/compat/p35_engine_source.cmake',
                 'src/compat/p35_layer_types.hpp',
                 'src/iq2/engine_trace.py', 'src/iq2/layer_operator.py', 'src/iq2/layer_projection.cc',
                 'src/iq2/layer_frames.py', 'src/iq2/fast.py', 'src/iq2/kernel_fast.cc', 'src/iq2/gemv_tile.cc',
                 'src/iq2/kernel_source.py', 'src/iq2/reference.py', 'src/iq2/sources.py',
                 'scripts/build-p35-engine.py', 'scripts/p35_engine_run.py',
                 'artifacts/upstream-sources/FastFlow-SDK/examples/iron/gemma4_gemm_dequant/overrides.hpp')]
        paths += [copied, original, Path(layer_design.__file__), Path(generator_build.__file__),
                  flm.gemma4e_root() / 'src/include/models/gemma4e/flm/aie2p/gemma4e_npu.hpp', *gen.glob('*.h')]
        if args.shadow_diagnostic:
            paths += [ROOT / 'src/compat/p35_engine_shadow_overrides.hpp', ROOT / 'scripts/p35_shadow_run.py',
                      ROOT / 'scripts/p0_baseline.py']
            report['shadow_images'] = {}
            for kind in ('stock','vendor'):
                staged = bundle / f'xclbins/Gemma4-E2B-IT-NPU2/shadow_{kind}.xclbin'
                if sha(staged) != sha(assets / staged.name): raise ValueError('Shadow image staging changed')
                report['shadow_images'][kind] = {'path':str(staged), 'sha256':sha(staged)}
        if args.rms_expression:
            paths += [ROOT / 'src/iq2/rms_boundary.py', ROOT / 'scripts/p0_baseline.py']
            paths += [ROOT / name for name in proof['source_sha256']]
        if args.rms_shadow:
            paths += [ROOT / 'src/compat/p35_engine_rms_shadow_overrides.hpp']
        report.update(status='extension_built', library=str(library), library_sha256=sha(library),
                      staged_layer_image=str(staged_image), staged_layer_image_sha256=sha(staged_image),
                      protected_after=after, source_sha256={str(p.relative_to(ROOT)): sha(p) for p in paths},
                      limits=['all model weights still Q4NX; this validates decode-array compatibility first',
                              'copied source has two observation hooks; installed SDK source unchanged',
                              'timings include debug capture and are not production performance evidence'])
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        (out / 'build-error.txt').write_text(traceback.format_exc())
        raise
    finally:
        save()
        print('Evidence:', out / 'build.json', flush=True)


if __name__ == '__main__':
    main()
