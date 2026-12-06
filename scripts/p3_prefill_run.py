#!/usr/bin/env python3
"""Run the real Gemma prefill hook in compare mode; correctness, not model speed."""

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
os.environ['OPENBLAS_NUM_THREADS'] = '2'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
from ml_dtypes import bfloat16
import p0_baseline as baseline
from p0_gemma_compare import memory_budget
from scripts.p3_reference import weights_from_ggml
from iq2.oracle import Oracle
from iq2.prefill_package import M, K, N, URL, inspect_package, fnv64
from iq2.projection import projection_gemm
from iq2.prefill_control import validate_control_contract
from aie.utils import set_current_device
from aie.iron.device import NPU2

MODEL = 'gemma4-open-it:e2b'


def completion_evidence(log):
    if 'INIT mode=compare layer=0 tensor=model.layers.0.self_attn.q_proj.weight K=1536 N=2048 payload=811008 hybrid_prefill_only=1' not in log:
        raise ValueError('Missing layer-0 IQ2 initialization evidence')
    calls = re.findall(r'Q_RETURN mode=compare layer=0 M=256 K=1536 N=2048 state=4 call=(\d+) compared_elements=524288 bit_mismatches=0', log)
    if len(calls) < 11 or list(map(int, calls)) != list(range(1, len(calls) + 1)):
        raise ValueError('Expected consecutive, completed IQ2/control comparisons on warmup and ten requests')
    return {'completed_layer0_projections': len(calls), 'elements_compared_per_call': M * N,
            'native_state': 4, 'SDK_control_bits_exact': True}


def main():
    root = ROOT / 'artifacts/p3/prefill'
    out = root / dt.datetime.now(dt.timezone.utc).strftime('run-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    report = {'status': 'preparing', 'hardware_dispatch': False,
              'scope': 'one_layer0_Q_prefill_projection_in_real_Gemma_engine',
              'mode': 'compare', 'full_IQ2_model': False,
              'performance_comparison_valid': False,
              'limits': ['hybrid: one prefill Q uses IQ2, all other projections/decode remain Q4NX',
                         'original Q4NX and expanded engine buffers are still allocated',
                         'compare mode runs a second GEMM and keeps BFP/reference/capture buffers',
                         'no model RAM saving or production speed/quality claim']}
    try:
        if not Path('/dev/accel/accel0').is_char_device():
            raise RuntimeError('Run in the host terminal with /dev/accel/accel0')
        build = json.loads((root / 'build.json').read_text())
        if build['status'] != 'extension_built':
            raise RuntimeError('Build the candidate extension first')
        bundle = Path(build['bundle'])
        library = Path(build['library'])
        if hashlib.sha256(library.read_bytes()).hexdigest() != build['library_sha256']:
            raise ValueError('Candidate extension library changed')
        for name, digest in build['source_sha256'].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError('Candidate source changed; rebuild before running: ' + name)
        weights = root / 'weights'
        metadata = json.loads((weights / 'provenance.json').read_text())
        data, reference = (weights / 'package.bin').read_bytes(), (weights / 'reference.bfp.bin').read_bytes()
        pkg = inspect_package(data)
        manifest = json.loads((weights / 'package.json').read_text())
        with set_current_device(NPU2()):
            validate_control_contract(manifest)
        if (metadata.get('source') != URL or metadata.get('sha256') != pkg['raw_GGUF_tensor_sha256']
                or hashlib.sha256((weights / 'gguf-iq2.bin').read_bytes()).hexdigest() != metadata['sha256']
                or hashlib.sha256(data).hexdigest() != manifest['package_sha256']
                or hashlib.sha256(reference).hexdigest() != manifest['reference_BFP_sha256']
                or len(reference) != pkg['reference_BFP_bytes'] or fnv64(reference) != pkg['reference_BFP_fnv64']):
            raise ValueError('Sidecar provenance/checksum mismatch')
        target = bundle / 'xclbins/Gemma4-E2B-IT-NPU2/iron/p3_iq2'
        target.mkdir(parents=True, exist_ok=True)
        for name in ('package.bin', 'reference.bfp.bin', 'package.json', 'provenance.json'):
            shutil.copyfile(weights / name, target / name)
        catalog = json.loads((bundle / 'catalog/model-list.json').read_text())['models']['gemma4-open-it']['e2b']
        available = baseline.counters('/proc/meminfo', {'MemAvailable'})['MemAvailable']
        report['memory_budget'] = memory_budget(available, catalog['footprint'])
        print(f'Available memory: {available / 1024**2:.2f} GiB', flush=True)
        report.update(package=pkg, provenance=metadata, library=str(library),
                      library_sha256=build['library_sha256'])
        # baseline.main owns one server and stops it in its finally block.
        # Its timings are recorded as diagnostics only, not compared with P0.
        os.environ['FLM_P3_IQ2_MODE'] = 'compare'
        os.environ['FLM_P3_IQ2_CAPTURE_DIR'] = str(out / 'capture')
        baseline.main(['--model', MODEL, '--model-extension', str(bundle / 'extension.json'),
                       '--iterations', '10', '--max-tokens', '32', '--context', '2048',
                       '--skip-pull', '--logprobs', '--output-dir', str(out / 'engine')])
        engine = json.loads((out / 'engine/result.json').read_text())
        if engine['status'] != 'pass' or not engine['extension'].get('mapped_by_server'):
            raise RuntimeError('The expected extension did not complete a real engine run')
        report['hardware_dispatch'] = True
        report['completion'] = completion_evidence((out / 'engine/server.log').read_text())
        a = np.fromfile(out / 'capture/A.u16', np.uint16).reshape(M, K).view(bfloat16)
        actual = np.fromfile(out / 'capture/Q-native.u16', np.uint16).reshape(M, N).view(bfloat16)
        control = np.fromfile(out / 'capture/Q-control.u16', np.uint16).reshape(M, N).view(bfloat16)
        np.testing.assert_array_equal(actual.view(np.uint16), control.view(np.uint16))
        w = weights_from_ggml((weights / 'gguf-iq2.bin').read_bytes(), K, N, Oracle())
        with set_current_device(NPU2()):
            op = projection_gemm(M, K, N)
            expected = op.reference(A=a, B=w.T)
            verdicts = op.judge({'A': a, 'B': w.T}, {'C': actual}, op.resolved().tolerance(), {'C': expected})
        report['captured_numerical_verdicts'] = {name: str(v) for name, v in verdicts.items()}
        if not all(bool(v) for v in verdicts.values()):
            raise RuntimeError('Captured engine projection failed the unchanged SDK numerical budget')
        report['capture_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (out / 'capture').iterdir()}
        report['engine_result'] = str(out / 'engine/result.json')
        report['model_files'] = engine['model_files']
        report['status'] = 'single_prefill_projection_integration_pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    main()
