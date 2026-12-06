#!/usr/bin/env python3
"""Validate the new mixed decode array in Q4NX passthrough before enabling IQ2."""

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import traceback
ROOT = Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'), OPENBLAS_NUM_THREADS='2')
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts')]
import numpy as np
from ml_dtypes import bfloat16
import p0_baseline as baseline
from p0_gemma_compare import compare_sample, memory_budget


class NumericalMismatch(ValueError):
    def __init__(self, comparison):
        super().__init__('Candidate output/logprobs differ beyond the observed baseline repeat')
        self.comparison = comparison


def completed_steps(log, minimum, maximum):
    if 'INIT mode=passthrough layer_backend=mixed_array weights=Q4NX prefill=P0' not in log:
        raise ValueError('Missing passthrough-array initialization evidence')
    records = re.findall(r'DECODE_DONE mode=passthrough path=(\w+) context=(\d+) count=(\d+) state=(\d+)', log)
    if (len(records) != log.count('DECODE_DONE') or not minimum <= len(records) <= maximum
            or [int(r[2]) for r in records] != list(range(1, len(records) + 1))
            or any(r[0] != 'runlist' or r[3] != '4' for r in records)):
        raise ValueError('Missing, unsuccessful or nonconsecutive completed runlist steps')
    if 'CAPTURE stage=decode_after_embedding_before_layers' not in log:
        raise ValueError('Missing real decode input capture')
    return {'completed_decode_steps': len(records), 'path': 'runlist', 'first_context_len': int(records[0][1]),
            'state': 4, 'mode': 'Q4NX_passthrough'}


def numerical_comparison(original, candidate):
    for row in (original, candidate):
        if row['status'] != 'pass' or not row['extension'].get('mapped_by_server'):
            raise ValueError('Both engines must finish with the selected library mapped')
    for key in ('model', 'backend', 'context', 'seed', 'temperature', 'max_tokens', 'prompt', 'iterations'):
        if original[key] != candidate[key]:
            raise ValueError('Unmatched engine parameter: ' + key)
    if original['extension']['library_sha256'] == candidate['extension']['library_sha256']:
        raise ValueError('Candidate is the baseline library')
    identity = lambda row: {(x['path'], x['sha256']) for x in row['model_files']}
    if not identity(original) or identity(original) != identity(candidate):
        raise ValueError('Model weight files changed between arms')
    if len(original['samples']) != len(candidate['samples']) or len(candidate['samples']) < 10:
        raise ValueError('Require ten completed measured requests in each arm')
    calibration = compare_sample(original['samples'][0], original['repeat_first'])
    comparisons = [compare_sample(a, b) for a, b in zip(original['samples'], candidate['samples'], strict=True)]
    same = ('content_equal', 'reasoning_equal', 'tokens_equal', 'top5_candidate_sets_equal')
    differences = ('max_abs_selected_logprob_diff', 'max_abs_common_top5_logprob_diff')
    if not all(calibration[k] for k in same):
        raise ValueError('Baseline repeat did not reproduce the same tokens/candidates')
    rejected = [i for i,row in enumerate(comparisons)
                if not all(row[k] for k in same) or any(row[k] is None or calibration[k] is None or row[k] > calibration[k] for k in differences)]
    result = {'assessment': 'rejected' if rejected else 'within_observed_baseline_repeat',
              'calibration': calibration, 'paired_samples': comparisons, 'rejected_pair_indices': rejected}
    if rejected:
        raise NumericalMismatch(result)
    return result


def capture_manifest(directory, first_context):
    metadata = json.loads((directory / 'metadata.json').read_text())
    if (metadata.get('mode') != 'passthrough' or metadata.get('layer_type') != 'swa'
            or metadata.get('layer_index') != 0 or metadata.get('context_len') != first_context):
        raise ValueError('Unexpected decode capture provenance')
    from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE
    from iron.operators.flm.layer.design import LayerDims, LayerType
    from iron.operators.flm.layer import reference
    dims = LayerDims(FLM_GEMMA4_E2B_DECODE, LayerType.SWA)
    arrays = {name: np.fromfile(directory / filename, dtype) for name, filename, dtype in
              [('x', 'x.u16', np.uint16), ('proj', 'proj.bin', np.uint8), ('rms', 'rms.u16', np.uint16),
               ('rope_rms', 'rope_rms.u16', np.uint16), ('kv', 'kv.u16', np.uint16)]}
    # The engine rounds its 3*D hidden-state allocation to 8192 elements.
    # DecodeLayer's semantic input is the first 4608 elements.
    if (arrays['x'].size != 8192 or arrays['rms'].size != 6144
            or arrays['proj'].size < 2 * sum(w.size for w in dims.weights.values())
            or arrays['kv'].size != 262144 or arrays['rope_rms'].size < reference.rope_rms_layout(dims)['size']):
        raise ValueError('Real engine capture shape differs from the audited decode layer')
    q = reference._query(dims, reference.proj_layout(dims), arrays['x'], arrays['proj'], arrays['rms'],
                         arrays['rope_rms'], reference.rope_rms_layout(dims))
    if q.shape != (8, 256) or not np.isfinite(q).all():
        raise ValueError('Real capture cannot produce a finite reference query')
    return {'source': 'real Gemma engine forward(), after embedding before the decode runlist',
            'metadata': metadata, 'reference_query_finite': True, 'x_semantic_elements': 4608,
            'files': {p.name: {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                      for p in directory.iterdir() if p.is_file()},
            'limits': 'Input capture only; layer-0 output has not been independently captured in the engine'}


def validate_reusable_baseline(directory, expected_library_sha256):
    directory = Path(directory).resolve()
    report = json.loads((directory / 'result.json').read_text())
    if (report.get('status') != 'pass' or report.get('model') != 'gemma4-open-it:e2b' or report.get('backend') != 'flm'
            or report.get('sdk_version') != '0.1.0' or report.get('iterations') != 10
            or report.get('context') != 2048 or report.get('max_tokens') != 32
            or report.get('seed') != 42 or report.get('temperature') != 0
            or report.get('prompt') != baseline.PROMPT or len(report.get('samples', [])) != 10
            or not report.get('repeat_first') or not report.get('extension', {}).get('mapped_by_server')
            or report['extension'].get('library_sha256') != expected_library_sha256):
        raise ValueError('Reusable baseline must be a completed matching P0 run with repeat and unchanged library')
    for trial in range(11):
        if not (directory / f'request-{trial:02d}.json').is_file():
            raise ValueError('Reusable baseline is missing request payloads')
    if json.loads((directory / 'request-01.json').read_text()) != json.loads((directory / 'request-repeat-first.json').read_text()):
        raise ValueError('Reusable baseline repeat uses a different request')
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-baseline', type=Path, help='Reuse a matching completed P0 baseline including its repeat')
    parser.add_argument('--build-root', type=Path, default=ROOT / 'artifacts/p3/engine-bridge',
                        help='Build manifest and output directory for the selected engine bundle')
    args = parser.parse_args(argv)
    root = args.build_root.resolve()
    out = root / dt.datetime.now(dt.timezone.utc).strftime('run-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    report = {'status': 'preparing', 'hardware_dispatch': False, 'mode': 'Q4NX_passthrough',
              'engine_decode_IQ2_enabled': False, 'full_IQ2_model': False, 'performance_comparison_valid': False,
              'limits': ['compatibility of mixed array and generated sequences with real Q4NX engine weights first',
                         'no IQ2 weights injected into model decode yet', 'no model memory or speed claim']}
    try:
        if not Path('/dev/accel/accel0').is_char_device():
            raise RuntimeError('Run in the host terminal with /dev/accel/accel0')
        build = json.loads((root / 'build.json').read_text())
        if build['status'] != 'extension_built': raise ValueError('Build the engine bridge first')
        if Path(build['bundle']).resolve().parent != root or build.get('shadow_diagnostic'):
            raise ValueError('Select the matching non-shadow engine bundle')
        report['rms_variant'] = build.get('rms_variant','sdk')
        (out / 'build-snapshot.json').write_text(json.dumps(build,indent=2) + '\n')
        if hashlib.sha256(Path(build['library']).read_bytes()).hexdigest() != build['library_sha256']:
            raise ValueError('Candidate library changed')
        if hashlib.sha256(Path(build['staged_layer_image']).read_bytes()).hexdigest() != build['staged_layer_image_sha256']:
            raise ValueError('Staged decode array differs from the compiled sequence family')
        for name, digest in build['protected_after'].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError('A protected baseline/prefill artifact changed: ' + name)
        for name, digest in build['source_sha256'].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError('Candidate source changed; rebuild first: ' + name)
        bundle = Path(build['bundle'])
        catalog = json.loads((bundle / 'catalog/model-list.json').read_text())['models']['gemma4-open-it']['e2b']
        available = baseline.counters('/proc/meminfo', {'MemAvailable'})['MemAvailable']
        report['memory_budget'] = memory_budget(available, catalog['footprint'])
        baseline_manifest = ROOT / 'artifacts/p0/gemma4-gemm-dequant/engine/bundle/extension.json'
        if args.reuse_baseline:
            original_library = 'artifacts/p0/gemma4-gemm-dequant/engine/bundle/lib/libgemma4e_open_extension.so'
            source = validate_reusable_baseline(args.reuse_baseline, build['protected_after'][original_library])
            (out / 'baseline').symlink_to(source, target_is_directory=True)
            report['baseline_reused_from'] = str(source)
            print('Reusing completed baseline:', source, flush=True)
        for arm, manifest in [('baseline', baseline_manifest), ('candidate', bundle / 'extension.json')]:
            if arm == 'baseline' and args.reuse_baseline:
                continue
            print('engine', arm, flush=True)
            if arm == 'candidate': os.environ['FLM_P35_CAPTURE_DIR'] = str(out / 'capture')
            else: os.environ.pop('FLM_P35_CAPTURE_DIR', None)
            argv = ['--model', 'gemma4-open-it:e2b', '--model-extension', str(manifest), '--iterations', '10',
                    '--max-tokens', '32', '--context', '2048', '--skip-pull', '--logprobs', '--output-dir', str(out / arm)]
            if arm == 'baseline': argv.append('--repeat-first')
            baseline.main(argv)
        original, candidate = [json.loads((out / arm / 'result.json').read_text()) for arm in ('baseline', 'candidate')]
        for trial in range(11):
            filename = f'request-{trial:02d}.json'
            if json.loads((out / 'baseline' / filename).read_text()) != json.loads((out / 'candidate' / filename).read_text()):
                raise ValueError('Request payloads differ: ' + filename)
        samples = [candidate['warmup'], *candidate['samples']]
        minimum = sum(max(1, s['usage']['completion_tokens'] - 1) for s in samples)
        maximum = sum(s['usage']['completion_tokens'] for s in samples)
        report['completion'] = completed_steps((out / 'candidate/server.log').read_text(), minimum, maximum)
        report.update(hardware_dispatch=True, library_sha256=build['library_sha256'],
                      engine_results={arm: str(out / arm / 'result.json') for arm in ('baseline', 'candidate')})
        report['capture'] = capture_manifest(out / 'capture', report['completion']['first_context_len'])
        report['numerical_comparison'] = numerical_comparison(original, candidate)
        report.update(status='engine_decode_passthrough_pass')
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        if isinstance(exc, NumericalMismatch):
            report['numerical_comparison'] = exc.comparison
        log = out / 'candidate/server.log'
        if log.is_file():
            markers = [line for line in log.read_text(errors='replace').splitlines() if 'P35ENGINE' in line and 'ERROR stage=' in line]
            if markers:
                report['candidate_error_markers'] = markers[-8:]
                print('Candidate diagnostic:', markers[-1], flush=True)
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    main()
