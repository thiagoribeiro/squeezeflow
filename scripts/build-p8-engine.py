#!/usr/bin/env python3
"""P8: compile the engine with the hybrid prompt path (no hardware execution).

P7.1's decode (fused NPU layer, IQ2P blocks) plus a batched prompt path
(src/compat/p8_overrides.hpp): the prompt goes through the layers in chunks
of 16 tokens; the q/o/up_gate/down projections run on the NPU
(src/flm_iq2/prefill_proj.py, the decode kernel's arithmetic per token,
reading the same layer buffers) and the other stages on the CPU in fp32.

1. Reuses P7.1's layer xclbin, sequence headers and layer blobs (read-only:
   artifacts/p7/engine-compact must be built and current).
2. Builds PrefillProj for every (layer type, projection): one core program,
   so one prefill.xclbin and one instruction stream per shape.
3. Writes gen/p8_layout.h (offsets and sizes per layer type).
4. Builds the engine in artifacts/p8/engine.
"""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/p8/npu-cache'), OPENBLAS_NUM_THREADS='2',
                  OMP_NUM_THREADS='2')
from flm_iq2 import compact_layer
compact_layer.apply()  # compact (3584-byte) block offsets in LayerDims
import aie.utils as aie_utils
from aie.iron.device import NPU2
from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE
from iron.operators.flm.layer.design import LayerDims, LayerType
import fastflow_sdk_fastflowlm as flm
import fastflow_sdk_runtime as runtime
import fastflow_sdk_compiler as compiler

OUT = ROOT / 'artifacts/p8/engine'
P7 = ROOT / 'artifacts/p7/engine-compact'
CONTROL = ROOT / 'artifacts/p4/full-model'
M = 16
G = 4  # tokens per register group (prefill_proj.cc)
# gemma4e_layer_type_t: bit 0 global, bit 1 skip
TYPES = {0: 'swa', 1: 'global', 2: 'swa_skip', 3: 'global_skip'}
PROJS = ('q', 'o', 'up_gate', 'down')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_p7():
    build = json.loads((P7 / 'build.json').read_text())
    if build['status'] != 'p7_engine_built_native_validation_pending': raise ValueError('Build P7.1 first')
    for name, digest in {**build['source_sha256'], **build['asset_sha256']}.items():
        if sha(ROOT / name) != digest: raise ValueError('P7.1 build is stale: ' + name)
    weights = Path(build['weights_dir'])
    for name, size in build['weights_manifest']['sizes'].items():
        if (weights / name).stat().st_size != size: raise ValueError('P7.1 layer blob changed: ' + name)
    return build


def shapes(sizes):
    """Per layer type: dims, blob size and each projection's (offset, K, N)."""
    out = {}
    for code, name in TYPES.items():
        dims = LayerDims(FLM_GEMMA4_E2B_DECODE, LayerType(name))
        layers = [i for i in range(35) if ('global' if i % 5 == 4 else 'swa') + ('_skip' if i >= 15 else '') == name]
        blob = {sizes['blk.%02d.iq2p' % i] for i in layers}
        if len(blob) != 1: raise ValueError('layer blobs of one type differ in size')
        w = dims.weights
        projs = {'q': (2 * w['qkv'].offset, w['qkv'].din, dims.dq),
                 **{p: (2 * w[p].offset, w[p].din, w[p].dout) for p in ('o', 'up_gate', 'down')}}
        out[code] = dict(name=name, dims=dims, blob=blob.pop(), projs=projs, layers=layers)
    return out


def build_prefill(assets, table):
    from flm_iq2.prefill_proj import PrefillProj, sources_digest
    compact_layer.apply()
    pdis, insts = set(), {}
    with aie_utils.set_current_device(NPU2()), (OUT / 'prefill-build.log').open('w') as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        for code, t in table.items():
            for p in PROJS:
                off, k, n = t['projs'][p]
                # groups=0: all M tokens; groups=1: the first 2G (half the cost)
                for groups, suffix in ((0, ''), (1, '_half')):
                    op = PrefillProj(blob_bytes=t['blob'], offset=off, K=k, N=n, M=M, G=G, groups=groups)
                    b = op.compile()
                    d = Path(b.entry.directory)
                    pdis.add(sha(d / 'main.pdi'))
                    name = 'p8_%s_%s%s.bin' % (t['name'], p, suffix)
                    shutil.copy2(d / 'insts.bin', assets / name)
                    insts[(code, p, groups)] = name
                    image = b.image
    if len(pdis) != 1: raise ValueError('prefill shapes do not share one core program')
    shutil.copy2(image, assets / 'prefill.xclbin')
    return sources_digest()


def write_layout(path, table):
    g = FLM_GEMMA4_E2B_DECODE
    rows = []
    for code in range(4):
        t = table[code]; d = t['dims']; w = d.weights
        p = {k: v for k, v in t['projs'].items()}
        rows.append('  {%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %dull, "p8_%s_"}' % (
            int(d.swa), int(d.skip), d.dh, d.dq, d.dk,
            p['q'][0], p['o'][0], p['up_gate'][0], p['down'][0], p['up_gate'][2], p['down'][1],
            2 * w['pli_down'].offset, 2 * w['pli_gate'].offset, 2 * w['pli_up'].offset,
            w['pli_down'].dout, w['pli_down'].din, w['pli_up'].dout, w['pli_up'].din, t['blob'], t['name']))
    path.write_text(
        '#pragma once\n// Generated by scripts/build-p8-engine.py: layer geometry and offsets in the P7.1 layer blobs.\n'
        '#include <cstddef>\nnamespace p8layout {\n'
        'constexpr int M = %d, G = %d, D = %d, H = %d, P = %d, GLU_SLICE = %d;\n'
        'constexpr float PLI_INPUT_SCALE = %r, PLI_PROJECTION_SCALE = %r;\n'
        'struct Type { int swa, skip, dh, dq, dk, q_off, o_off, up_gate_off, down_off, up_gate_n, down_k,\n'
        '  pli_down_off, pli_gate_off, pli_up_off, pli_rows, pli_cols, pli_up_rows, pli_up_cols; unsigned long long blob; const char* insts; };\n'
        '// Indexed by gemma4e_layer_type_t (bit 0 global, bit 1 skip). Offsets in bytes.\n'
        'constexpr Type types[4] = {\n%s\n};\n}\n' % (
            M, G, g.model_dim, g.num_attn_heads, g.pli_d, g.glu_slice, float(g.pli_input_scale),
            float(g.pli_projection_scale), ',\n'.join(rows)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    control = json.loads((CONTROL / 'build.json').read_text())
    protected = {str(Path(control['library']).relative_to(ROOT)): control['library_SHA256'], **control['source_sha256']}
    for name, digest in protected.items():
        if sha(ROOT / name) != digest: raise ValueError('Control artifact changed: ' + name)
    report = {'status': 'building', 'hardware_dispatch': False, 'stages': {},
              'scope': 'P7.1 decode + hybrid prompt path: NPU projections (IQ2P, 16 tokens per call), CPU fp32 stages'}
    try:
        p7 = check_p7()
        sizes = p7['weights_manifest']['sizes']
        assets = OUT / 'assets/Gemma4-E2B-IT-NPU2'
        if assets.exists(): shutil.rmtree(assets)
        shutil.copytree(P7 / 'assets/Gemma4-E2B-IT-NPU2', assets)
        gen = OUT / 'gen'
        if gen.exists(): shutil.rmtree(gen)
        shutil.copytree(P7 / 'gen', gen)
        table = shapes(sizes)
        print('prefill xclbin', flush=True)
        digest = build_prefill(assets, table)
        write_layout(gen / 'p8_layout.h', table)
        copied = OUT / 'source'
        if copied.exists(): shutil.rmtree(copied)
        from flm_iq2.engine_p8 import copy_p8_engine
        copy_p8_engine(flm.gemma4e_root() / 'src/detail/gemma4e_npu', copied)
        includes = [ROOT / 'src/compat', ROOT / 'artifacts/upstream-sources/FastFlow-SDK/examples/iron/gemma4_gemm_dequant',
                    copied, gen, Path(compiler.__file__).parent / 'include']
        cache, bundle = OUT / 'cmake', OUT / 'bundle'
        commands = [('configure', ['cmake', '-S', str(flm.gemma4e_root()), '-B', str(cache), '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release', '-DFASTFLOW_SDK_ROOT=' + str(runtime.package_root()),
            '-DFLM_ENGINE_LIB_DIR=' + str(flm.engine_lib_dir()), '-DFLM_IRON_INCLUDE_DIRS=' + ';'.join(map(str, includes)),
            '-DFLM_EXTENSION_ENGINE_HEADER=p8_overrides.hpp',
            '-DFLM_OVERRIDE_FLAGS=-include "' + str(ROOT / 'src/compat/p0_sdk_includes.hpp') + '"',
            '-DFLM_EXTENSION_BUNDLE_DIR=' + str(bundle), '-DFLM_GEMMA4_XCLBIN_DIR=' + str(assets),
            '-DCMAKE_PROJECT_INCLUDE=' + str(ROOT / 'src/compat/p8_source.cmake'), '-DP4_ENGINE_COPY=' + str(copied)]),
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
        paths = [ROOT / p for p in ['src/compat/p8_overrides.hpp', 'src/compat/p8_source.cmake', 'src/flm_iq2/prefill_proj.py', 'src/flm_iq2/prefill_proj.cc',
                 'src/flm_iq2/iq2p_m.h', 'src/flm_iq2/engine_p8.py', 'scripts/build-p8-engine.py']] + list(copied.iterdir()) + list(gen.iterdir())
        library = bundle / 'lib/libgemma4e_open_extension.so'
        report.update(status='p8_engine_built_native_validation_pending', library=str(library), library_SHA256=sha(library),
                      prefill_kernel_digest=digest, prefill_tokens_per_call=M, weights_dir=p7['weights_dir'],
                      weights_manifest=p7['weights_manifest'], p7_library_SHA256=p7['library_SHA256'],
                      source_sha256={**p7['source_sha256'],
                                     **{str(p.relative_to(ROOT)): sha(p) for p in paths if p.is_file()}},
                      asset_sha256={str(p.relative_to(ROOT)): sha(p) for p in assets.iterdir() if p.is_file()})
        # P7's generated sources live in P7's own directories; the copies here are hashed above.
        report['source_sha256'] = {k: v for k, v in report['source_sha256'].items() if (ROOT / k).is_file()}
    except BaseException as error:
        report.update(status='failed', error=str(error)); raise
    finally:
        (OUT / 'build.json').write_text(json.dumps(report, indent=2) + '\n'); print('Evidence:', OUT / 'build.json', flush=True)


if __name__ == '__main__':
    main()
