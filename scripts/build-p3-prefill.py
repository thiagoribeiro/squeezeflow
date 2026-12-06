#!/usr/bin/env python3
"""Build an isolated extension for one IQ2 prefill projection; no model execution."""

import contextlib
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
os.environ['OPENBLAS_NUM_THREADS'] = '2'
sys.path.insert(0, str(ROOT / 'src'))
from aie.iron.device import NPU2
from aie.utils import set_current_device
from iq2.batched_operator import IQ2BatchedProjection
from iq2.prefill_package import M, K, N
from iq2.prefill_control import engine_control_gemm, SOURCE as CONTROL_SOURCE
import fastflow_sdk_compiler as compiler
import fastflow_sdk_fastflowlm as flm
import fastflow_sdk_runtime as runtime


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if version('fastflow-sdk') != '0.1.0':
        raise RuntimeError('Requires pinned SDK 0.1.0')
    out = ROOT / 'artifacts/p3/prefill'
    out.mkdir(parents=True, exist_ok=True)
    baseline = ROOT / 'artifacts/p0/gemma4-gemm-dequant'
    assets = out / 'assets/Gemma4-E2B-IT-NPU2'
    bundle = out / 'bundle'
    base_assets = baseline / 'xclbins/Gemma4-E2B-IT-NPU2'
    base_library = baseline / 'engine/bundle/lib/libgemma4e_open_extension.so'
    build_cache = baseline / 'engine'
    if not base_library.is_file() or not (build_cache / 'build.ninja').is_file():
        raise RuntimeError('The validated P0 extension build cache is required')
    before = sha(base_library)
    report = {'status': 'building', 'hardware_dispatch': False, 'scope': 'single_Gemma_layer0_Q_prefill_hybrid',
              'shared_build_cache': str(build_cache), 'baseline_library_sha256_before': before,
              'bundle': str(bundle), 'operators': {}, 'stages': {}}
    started = time.monotonic()

    def save():
        (out / 'build.json').write_text(json.dumps(report, indent=2) + '\n')

    def stage(name, command, timeout):
        path = out / (name + '.log')
        print(name, 'log:', path, flush=True)
        with path.open('w') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        report['stages'][name] = {'command': command, 'exit_code': result.returncode, 'log': str(path)}
        save()
        if result.returncode:
            lines = path.read_text(errors='replace').splitlines()
            errors = [line for line in lines if 'error:' in line or 'undefined reference' in line]
            raise RuntimeError(name + ' failed: ' + '\n'.join((errors or lines)[-8:]))

    env = dict(os.environ, CARGO_HOME=str(ROOT / 'artifacts/cargo'), FLM_DISABLE_UPDATE_CHECK='1', OMP_NUM_THREADS='2')
    try:
        assets.mkdir(parents=True, exist_ok=True)
        for child in base_assets.iterdir():
            if child.name == 'iron':
                continue
            dest = assets / child.name
            if not dest.exists():
                dest.symlink_to(child.resolve(), target_is_directory=child.is_dir())
        (assets / 'iron/p3_iq2').mkdir(parents=True, exist_ok=True)
        for child in (base_assets / 'iron').iterdir():
            dest = assets / 'iron' / child.name
            if not dest.exists():
                dest.symlink_to(child.resolve(), target_is_directory=child.is_dir())
        with set_current_device(NPU2()):
            for name, op in [('native', IQ2BatchedProjection(M=M, K=K, N=N)),
                             ('control', engine_control_gemm())]:
                print('compile', name, f'M{M}/K{K}/N{N}', flush=True)
                with (out / (name + '-build.log')).open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    built = op.compile()
                report['operators'][name] = {'image': str(built.image), 'instructions': str(built.insts),
                                             'image_sha256': sha(Path(built.image)), 'instructions_sha256': sha(Path(built.insts)),
                                             'argument_order': [b.name for b in op.buffers]}
                if name == 'native':
                    if report['operators'][name]['argument_order'] != ['A', 'packed', 'C']:
                        raise RuntimeError('Wrong native argument order')
                    shutil.copyfile(built.image, assets / 'iq2_prefill.xclbin')
                    shutil.copyfile(built.insts, assets / 'iron/p3_iq2/native.bin')
                else:
                    # Keep the already validated shared SDK MM image and verify
                    # that this shape's control targets that exact configuration.
                    if sha(Path(built.image)) != sha(assets / 'mm.xclbin'):
                        raise RuntimeError('Control GEMM image differs from the P0 MM family')
                    target = assets / f'iron/gemm_M{M}_K{K}_N{N}.bin'
                    if sha(Path(built.insts)) != sha(target):
                        raise RuntimeError('Control sequence differs from the validated P0 shape')
                save()
        includes = [ROOT / 'src/compat', ROOT / 'artifacts/upstream-sources/FastFlow-SDK/examples/iron/gemma4_gemm_dequant',
                    Path(compiler.__file__).parent / 'include']
        stage('configure', ['cmake', '-S', str(flm.gemma4e_root()), '-B', str(build_cache), '-G', 'Ninja',
              '-DCMAKE_BUILD_TYPE=Release', '-DFASTFLOW_SDK_ROOT=' + str(runtime.package_root()),
              '-DFLM_ENGINE_LIB_DIR=' + str(flm.engine_lib_dir()), '-DFLM_IRON_INCLUDE_DIRS=' + ';'.join(map(str, includes)),
              '-DFLM_EXTENSION_ENGINE_HEADER=p3_iq2_overrides.hpp',
              '-DFLM_OVERRIDE_FLAGS=-include "' + str(ROOT / 'src/compat/p0_sdk_includes.hpp') + '"',
              '-DFLM_EXTENSION_BUNDLE_DIR=' + str(bundle), '-DFLM_GEMMA4_XCLBIN_DIR=' + str(assets)], 180)
        stage('extension', ['cmake', '--build', str(build_cache), '--parallel', '2'], 1800)
        library = bundle / 'lib/libgemma4e_open_extension.so'
        report.update(status='extension_built', library=str(library), library_sha256=sha(library),
                      baseline_library_sha256_after=sha(base_library))
        if report['baseline_library_sha256_after'] != before:
            raise RuntimeError('The baseline extension binary changed')
        report['source_sha256'] = {str(p.relative_to(ROOT)): sha(p) for p in
            [ROOT / 'src/compat/p3_iq2_overrides.hpp', ROOT / 'src/compat/p3_iq2_package.hpp',
             ROOT / 'src/iq2/prefill_control.py', CONTROL_SOURCE, Path(__file__)]}
        report['sdk_note'] = 'Shared CMake dependency cache reconfigured; baseline bundle/library retained, candidate bundle separate'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        (out / 'build-error.txt').write_text(traceback.format_exc())
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - started
        save()
        print('Evidence:', out / 'build.json', flush=True)


if __name__ == '__main__':
    main()
