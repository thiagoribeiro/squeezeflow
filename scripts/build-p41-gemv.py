#!/usr/bin/env python3
"""P4.1: compile the whole-GGUF engine with single-token GEMV (no hardware execution).

Separate bundle, CMake cache and assets under artifacts/p4/gemv-decode/engine;
the approved P4 control bundle and its source hashes are not touched.
"""
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'), OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from aie.utils import set_current_device
from aie.iron.device import NPU2
from iq2.gguf_operator import GGUFDecode
from iq2.gguf_gemv import GGUFGEMV32, GGUFGEMV32M, STRIDE, A_TILE, a_tile_m
from iq2.full_engine import copy_full_engine
from iq2.compact_gguf import MappedGGUF
import iq2.gguf_reference as gguf_reference
import fastflow_sdk_fastflowlm as flm
import fastflow_sdk_runtime as runtime
import fastflow_sdk_compiler as compiler

OUT = ROOT / 'artifacts/p4/gemv-decode/engine'
PROMPT_M = 16
NPU_FRACS = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75)
CONTROL = ROOT / 'artifacts/p4/full-model'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def p4_build_module():
    spec = importlib.util.spec_from_file_location('build_p4_full', ROOT / 'scripts/build-p4-full.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    # Keep oracle/host builds inside this bundle instead of the control directory.
    module.GGUFOracle = lambda: gguf_reference.GGUFOracle(OUT / 'oracle')
    module.HostGGUFDecode = lambda: gguf_reference.HostGGUFDecode(OUT / 'host')
    return module


def gemv_tensors(checkpoint):
    with MappedGGUF(checkpoint) as model:
        out = []
        for t in model.index['tensors']:
            name, kind, shape = t['name'], t['ggml_type'], t['shape']
            if len(shape) != 2 or kind not in STRIDE:
                continue
            if (name.startswith('blk.') and kind != 30) or name in ('per_layer_model_proj.weight', 'token_embd.weight'):
                out.append({'name': name, 'kind': kind, 'K': shape[0], 'N': shape[1]})
        return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    control = json.loads((CONTROL / 'build.json').read_text())
    protected = {str(Path(control['library']).relative_to(ROOT)): control['library_SHA256'], **control['source_sha256']}
    for name, digest in protected.items():
        if sha(ROOT / name) != digest: raise ValueError('Control artifact changed: ' + name)
    report = {'status': 'building', 'hardware_dispatch': False,
              'scope': 'Whole GGUF text model; prompt rows via NPU dequant+BF16 GEMM; one new token via GGUF GEMV per matrix',
              'stages': {}, 'protected_artifact_hashes': protected}
    try:
        complete = json.loads((ROOT / 'artifacts/p4/complete-model/result.json').read_text())
        p4_build_module().prepare_fixtures(OUT)
        tensors = gemv_tensors(complete['checkpoint'])
        # P6: ffn_gate and ffn_up share their input; one GEMV over both (2N rows).
        by_name = {t['name']: t for t in tensors}
        pairs = []
        for t in tensors:
            if t['name'].endswith('.ffn_gate.weight'):
                up = by_name.get(t['name'].replace('.ffn_gate.', '.ffn_up.'))
                if up and t['kind'] == up['kind'] == 16 and (t['K'], t['N']) == (up['K'], up['N']):
                    pairs.append({'name': t['name'].replace('.ffn_gate.weight', '.ffn_gate_up'), 'gate': t['name'],
                                  'up': up['name'], 'kind': 16, 'K': t['K'], 'N': t['N']})
        shapes = sorted({(t['kind'], t['K'], t['N']) for t in tensors} | {(16, p['K'], 2 * p['N']) for p in pairs})
        # P6 hybrid: NPU shapes over the first rows of an IQ2_XXS matrix (multiples of
        # 256); the CPU computes the remaining rows from the same packed buffer.
        split_shapes = {(16, k, int(n * f) // 256 * 256) for kind, k, n in shapes if kind == 16 for f in NPU_FRACS}
        split_shapes = {s for s in split_shapes if s[2] >= 256} - set(shapes)
        assets = OUT / 'assets/Gemma4-E2B-IT-NPU2'; assets.mkdir(parents=True, exist_ok=True)
        baseline = ROOT / 'artifacts/p0/gemma4-gemm-dequant'
        for file in (baseline / 'xclbins/Gemma4-E2B-IT-NPU2').iterdir():
            if file.is_file(): shutil.copy2(file, assets / file.name)
        images, pdi, spec_shapes = {}, {}, []
        with set_current_device(NPU2()), (OUT / 'operator-build.log').open('w') as log, \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            built = GGUFDecode(nblocks=4096).compile()
            shutil.copy2(built.image, assets / 'gguf_decode.xclbin')
            shutil.copy2(built.entry.directory / 'insts.bin', assets / 'gguf_decode.bin')
            for kind, k, n in sorted(set(shapes) | split_shapes):
                op = GGUFGEMV32(kind=kind, K=k, N=n); b = op.compile()
                digest = sha(Path(b.image).parent / 'main.pdi')
                if pdi.setdefault(kind, digest) != digest:
                    raise ValueError('GEMV core program differs between shapes of type %d' % kind)
                if kind not in images:
                    images[kind] = 'gemv_%d.xclbin' % kind; shutil.copy2(b.image, assets / images[kind])
                insts = 'gemv_%d_%d_%d.bin' % (kind, k, n)
                shutil.copy2(b.insts, assets / insts)
                spec_shapes.append({'kind': kind, 'K': k, 'N': n, 'insts': insts})
            # P6: prompt GEMV (PROMPT_M activation rows per dispatch), IQ2_XXS and BF16 shapes.
            images_m, pdi_m, shapes_m = {}, {}, []
            for kind, k, n in sorted(set(shapes) | split_shapes):
                if kind not in (16, 30): continue
                op = GGUFGEMV32M(kind=kind, K=k, N=n, M=PROMPT_M); b = op.compile()
                digest = sha(Path(b.image).parent / 'main.pdi')
                if pdi_m.setdefault(kind, digest) != digest:
                    raise ValueError('Prompt GEMV core program differs between shapes of type %d' % kind)
                if kind not in images_m:
                    images_m[kind] = 'gemv_m%d_%d.xclbin' % (PROMPT_M, kind); shutil.copy2(b.image, assets / images_m[kind])
                insts = 'gemv_m%d_%d_%d_%d.bin' % (PROMPT_M, kind, k, n)
                shutil.copy2(b.insts, assets / insts)
                shapes_m.append({'kind': kind, 'K': k, 'N': n, 'insts': insts})
        spec = {'images': {str(k): v for k, v in images.items()}, 'shapes': spec_shapes, 'tensors': tensors, 'pairs': pairs,
                'max_a_words': {str(k): max(K // 256 * A_TILE for kk, K, N in shapes if kk == k) for k in images},
                'max_c_words': {str(k): max(N * (K // 256) for kk, K, N in shapes if kk == k) for k in images},
                'core_program_pdi_sha256': {str(k): v for k, v in pdi.items()}, 'rows_per_group': 32,
                'prompt': {'M': PROMPT_M, 'images': {str(k): v for k, v in images_m.items()}, 'shapes': shapes_m,
                           'max_a_words': {str(k): max(K // 256 * a_tile_m(PROMPT_M) for kk, K, N in shapes if kk == k) for k in images_m},
                           'max_c_words': {str(k): max(N * (K // 256) * PROMPT_M for kk, K, N in shapes if kk == k) for k in images_m},
                           'core_program_pdi_sha256': {str(k): v for k, v in pdi_m.items()}}}
        (assets / 'gemv.json').write_text(json.dumps(spec, indent=1) + '\n')
        for name in ['decoder-selftest.input', 'decoder-selftest.expected', 'matrix-selftest.json']:
            shutil.copy2(OUT / name, assets / name)
        for file in OUT.glob('matrix-selftest-*.expected'): shutil.copy2(file, assets / file.name)
        print('GEMV shapes', len(shapes), 'images', len(images), 'tensors', len(tensors), flush=True)
        copied = OUT / 'source'
        if copied.exists(): shutil.rmtree(copied)
        copy_full_engine(flm.gemma4e_root() / 'src/detail/gemma4e_npu', copied)
        includes = [ROOT / 'src/compat', ROOT / 'artifacts/upstream-sources/FastFlow-SDK/examples/iron/gemma4_gemm_dequant',
                    copied, Path(compiler.__file__).parent / 'include']
        cache, bundle = OUT / 'cmake', OUT / 'bundle'
        commands = [('configure', ['cmake', '-S', str(flm.gemma4e_root()), '-B', str(cache), '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release', '-DFASTFLOW_SDK_ROOT=' + str(runtime.package_root()),
            '-DFLM_ENGINE_LIB_DIR=' + str(flm.engine_lib_dir()), '-DFLM_IRON_INCLUDE_DIRS=' + ';'.join(map(str, includes)),
            '-DFLM_EXTENSION_ENGINE_HEADER=p41_full_overrides.hpp',
            '-DFLM_OVERRIDE_FLAGS=-include "' + str(ROOT / 'src/compat/p0_sdk_includes.hpp') + '"',
            '-DFLM_EXTENSION_BUNDLE_DIR=' + str(bundle), '-DFLM_GEMMA4_XCLBIN_DIR=' + str(assets),
            '-DCMAKE_PROJECT_INCLUDE=' + str(ROOT / 'src/compat/p41_full_source.cmake'), '-DP4_ENGINE_COPY=' + str(copied)]),
            ('extension', ['cmake', '--build', str(cache), '--parallel', '2'])]
        env = dict(os.environ, CARGO_HOME=str(ROOT / 'artifacts/cargo'), FLM_DISABLE_UPDATE_CHECK='1')
        for name, command in commands:
            print(name, 'log:', OUT / (name + '.log'), flush=True)
            with (OUT / (name + '.log')).open('w') as log:
                result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
            report['stages'][name] = result.returncode
            if result.returncode: raise RuntimeError(name + ' failed; see ' + str(OUT / (name + '.log')))
        for name, digest in protected.items():
            if sha(ROOT / name) != digest: raise ValueError('Control artifact changed: ' + name)
        paths = [ROOT / p for p in ['src/compat/p41_full_overrides.hpp', 'src/compat/p6_kquant_avx512.hpp', 'src/compat/p6_iq2_grid.hpp', 'src/compat/p41_full_source.cmake', 'src/compat/p4_embedding.hpp',
                 'src/compat/p4_compact_weights.hpp', 'src/compat/p4_q5.hpp', 'src/iq2/full_engine.py', 'src/iq2/gguf_decode.cc',
                 'src/iq2/gguf_kquant.cc', 'src/iq2/gguf_gemv.cc', 'src/iq2/gguf_gemv.py', 'src/iq2/gemv_tile.cc',
                 'src/iq2/gguf_operator.py', 'src/iq2/gguf_reference.py', 'src/iq2/kernel_source.py', 'src/iq2/kernel_grouped.cc',
                 'scripts/build-p41-gemv.py']] + list(copied.iterdir())
        library = bundle / 'lib/libgemma4e_open_extension.so'
        report.update(status='whole_GGUF_extension_built_native_validation_pending', library=str(library), library_SHA256=sha(library),
                      gemv_shapes=len(shapes), gemv_images=len(images), gemv_tensors=len(tensors),
                      source_sha256={str(p.relative_to(ROOT)): sha(p) for p in paths if p.is_file()},
                      asset_sha256={str(p.relative_to(ROOT)): sha(p) for p in assets.iterdir() if p.is_file()},
                      protected_artifact_hashes={})
    except BaseException as error:
        report.update(status='failed', error=str(error)); raise
    finally:
        (OUT / 'build.json').write_text(json.dumps(report, indent=2) + '\n'); print('Evidence:', OUT / 'build.json', flush=True)


if __name__ == '__main__':
    main()
