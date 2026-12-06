#!/usr/bin/env python3
"""P7: compile the fused-layer GGUF engine (no hardware execution).

1. Builds FastFlowLM's fused decode layer (IRON DecodeLayer) with the IQ2P
   kernels (src/flm_iq2 overlay) and writes its sequence generators.
2. Transcodes every layer's GGUF tensors into IQ2P blobs (lossless), one file
   per layer under artifacts/p7/weights/ (reused when the GGUF and packer match).
3. Builds the engine (P4 adaptation + src/compat/p7_overrides.hpp).

P7.1 (default): compact blocks (src/flm_iq2/compact_layer.py). Output in
artifacts/p7/engine-compact and artifacts/p7/weights-compact; the P7 v1
bundle (artifacts/p7/engine, 5120-byte blocks) and the P4 control bundle are
not touched.
"""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from flm_iq2 import overlay, compact_layer
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(overlay.cache_home()), OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
import aie.utils as aie_utils
from aie.iron.device import NPU2
from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE
from iron.operators.flm.layer.op import DecodeLayer
from iron.operators.flm.layer.design import LayerType
import fastflow_sdk_fastflowlm as flm
import fastflow_sdk_runtime as runtime
import fastflow_sdk_compiler as compiler

OUT = ROOT / 'artifacts/p7/engine-compact'
WEIGHTS = ROOT / 'artifacts/p7/weights-compact'
CONTROL = ROOT / 'artifacts/p4/full-model'
BASELINE = ROOT / 'artifacts/p0/gemma4-gemm-dequant/xclbins/Gemma4-E2B-IT-NPU2'
PACKER = [ROOT / 'src/flm_iq2/pack.py', ROOT / 'src/flm_iq2/layer_blob.py', ROOT / 'src/flm_iq2/compact.py',
          ROOT / 'src/flm_iq2/compact_layer.py']


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def layer_type(i):
    return ('global' if i % 5 == 4 else 'swa') + ('_skip' if i >= 15 else '')


def write_generator(artifacts, path, namespace):
    """The layer's sequence generator as a header (as iron's gemma4_engine/build.py)."""
    cpp = (artifacts.entry.directory / 'dispatch_gen.cpp').read_text()
    includes, body = cpp[:cpp.index('extern "C"')].split('\ninline ', 1)
    path.write_text(f'{includes}\nnamespace p7seq::{namespace} {{\ninline {body}}}\n')


def build_layers(gen, assets):
    overlay.use()
    compact_layer.apply()
    built = {}
    with aie_utils.set_current_device(NPU2()), (OUT / 'layer-build.log').open('w') as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        for t in LayerType:
            op = DecodeLayer(geometry=FLM_GEMMA4_E2B_DECODE, layer_type=t)
            built[str(t)] = (op, op.compile())
    images = {sha(b.image) for _, b in built.values()}
    if len(images) != 1:
        raise ValueError('layer types do not share one xclbin')
    shutil.copy2(next(iter(built.values()))[1].image, assets / 'layer.xclbin')
    for t, (op, b) in built.items():
        write_generator(b, gen / f'layer_{t}.h', f'layer_{t}')
    return {t: op.dims for t, (op, _) in built.items()}


def build_weights(checkpoint, dims):
    from iq2.compact_gguf import MappedGGUF
    from flm_iq2 import layer_blob
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    stamp = {'gguf_sha256': json.loads((ROOT / 'artifacts/p4/complete-model/result.json').read_text())['publisher_SHA256'],
             'packer_sha256': {str(p.relative_to(ROOT)): sha(p) for p in PACKER}}
    manifest_path = WEIGHTS / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('stamp') == stamp and all((WEIGHTS / f).stat().st_size == n for f, n in manifest['sizes'].items()):
            return manifest
    sizes = {}
    with MappedGGUF(checkpoint) as gguf:
        for i in range(35):
            t0 = time.time()
            blob = layer_blob.layer_blob(gguf, i, dims[layer_type(i)])
            name = 'blk.%02d.iq2p' % i
            (WEIGHTS / name).write_bytes(blob.tobytes())
            sizes[name] = blob.size
            print('layer', i, layer_type(i), blob.size, 'bytes', round(time.time() - t0, 1), 's', flush=True)
    manifest = {'stamp': stamp, 'sizes': sizes, 'total_bytes': sum(sizes.values())}
    manifest_path.write_text(json.dumps(manifest, indent=1) + '\n')
    return manifest


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    control = json.loads((CONTROL / 'build.json').read_text())
    protected = {str(Path(control['library']).relative_to(ROOT)): control['library_SHA256'], **control['source_sha256']}
    for name, digest in protected.items():
        if sha(ROOT / name) != digest: raise ValueError('Control artifact changed: ' + name)
    report = {'status': 'building', 'hardware_dispatch': False, 'stages': {},
              'scope': 'Whole GGUF text model; every token through the fused NPU decode layer with IQ2P blocks; CPU Q5_K head'}
    try:
        complete = json.loads((ROOT / 'artifacts/p4/complete-model/result.json').read_text())
        assets = OUT / 'assets/Gemma4-E2B-IT-NPU2'
        if assets.exists(): shutil.rmtree(assets)
        assets.mkdir(parents=True)
        for file in BASELINE.iterdir():
            if file.is_file(): shutil.copy2(file, assets / file.name)
        gen = OUT / 'gen'; gen.mkdir(exist_ok=True)
        print('layer xclbin (overlay %s)' % overlay.digest(), flush=True)
        dims = build_layers(gen, assets)
        manifest = build_weights(complete['checkpoint'], dims)
        print('weights', manifest['total_bytes'], 'bytes in', WEIGHTS, flush=True)
        copied = OUT / 'source'
        if copied.exists(): shutil.rmtree(copied)
        from flm_iq2.engine import copy_p7_engine
        copy_p7_engine(flm.gemma4e_root() / 'src/detail/gemma4e_npu', copied)
        includes = [ROOT / 'src/compat', ROOT / 'artifacts/upstream-sources/FastFlow-SDK/examples/iron/gemma4_gemm_dequant',
                    copied, gen, Path(compiler.__file__).parent / 'include']
        cache, bundle = OUT / 'cmake', OUT / 'bundle'
        commands = [('configure', ['cmake', '-S', str(flm.gemma4e_root()), '-B', str(cache), '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release', '-DFASTFLOW_SDK_ROOT=' + str(runtime.package_root()),
            '-DFLM_ENGINE_LIB_DIR=' + str(flm.engine_lib_dir()), '-DFLM_IRON_INCLUDE_DIRS=' + ';'.join(map(str, includes)),
            '-DFLM_EXTENSION_ENGINE_HEADER=p7_overrides.hpp',
            '-DFLM_OVERRIDE_FLAGS=-include "' + str(ROOT / 'src/compat/p0_sdk_includes.hpp') + '"',
            '-DFLM_EXTENSION_BUNDLE_DIR=' + str(bundle), '-DFLM_GEMMA4_XCLBIN_DIR=' + str(assets),
            '-DCMAKE_PROJECT_INCLUDE=' + str(ROOT / 'src/compat/p7_source.cmake'), '-DP4_ENGINE_COPY=' + str(copied)]),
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
        paths = [ROOT / p for p in ['src/compat/p7_overrides.hpp', 'src/compat/p7_source.cmake', 'src/compat/p4_full_overrides.hpp',
                 'src/compat/p6_kquant_avx512.hpp', 'src/compat/p4_embedding.hpp', 'src/compat/p4_compact_weights.hpp',
                 'src/compat/p4_q5.hpp', 'src/iq2/full_engine.py', 'src/flm_iq2/engine.py', 'src/flm_iq2/iq2p.h',
                 'src/flm_iq2/decode_proj_main.cc', 'src/flm_iq2/decode_bf16_proj_helper.cc', 'src/flm_iq2/overlay.py',
                 'src/flm_iq2/compact.py', 'src/flm_iq2/compact_layer.py', 'scripts/p7_run.py',
                 'scripts/build-p7-engine.py', *[str(p.relative_to(ROOT)) for p in PACKER]]] + list(copied.iterdir()) + list(gen.iterdir())
        library = bundle / 'lib/libgemma4e_open_extension.so'
        report.update(status='p7_engine_built_native_validation_pending', library=str(library), library_SHA256=sha(library),
                      overlay_digest=overlay.digest(), weights_dir=str(WEIGHTS), weights_manifest=manifest,
                      source_sha256={str(p.relative_to(ROOT)): sha(p) for p in paths if p.is_file()},
                      asset_sha256={str(p.relative_to(ROOT)): sha(p) for p in assets.iterdir() if p.is_file()})
    except BaseException as error:
        report.update(status='failed', error=str(error)); raise
    finally:
        (OUT / 'build.json').write_text(json.dumps(report, indent=2) + '\n'); print('Evidence:', OUT / 'build.json', flush=True)


if __name__ == '__main__':
    main()
