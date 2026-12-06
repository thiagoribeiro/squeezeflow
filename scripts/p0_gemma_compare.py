#!/usr/bin/env python3
"""Compare stock and traced IRON Gemma E2B, one owned server at a time."""

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import p0_baseline as baseline

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'gemma4-open-it:e2b'
BUILD = ROOT / 'artifacts/p0/gemma4-gemm-dequant'


def memory_budget(available_kib, catalog_footprint):
    # Treat catalog GB as GiB conservatively; this is a planning estimate,
    # not a measured allocation. Keep another GiB for the desktop and runtime.
    required = math.ceil((float(catalog_footprint) + 1.0) * 1024**2)
    if available_kib < required:
        raise RuntimeError(f'Gemma memory budget: {available_kib / 1024**2:.2f} GiB available; '
                           f'need {required / 1024**2:.2f} GiB for catalog estimate + headroom. '
                           'Close unused applications and rerun; no applications were stopped.')
    return {'available_kib': available_kib, 'required_kib': required,
            'catalog_footprint': catalog_footprint, 'additional_headroom_gib': 1.0}


def token_key(entry):
    return entry['token'], tuple(entry['bytes']) if entry.get('bytes') is not None else None


def generated(sample):
    tokens, content, reasoning = [], [], []
    for event in sample['events']:
        for choice in event.get('choices', []):
            delta = choice.get('delta', {})
            content.append(delta.get('content') or '')
            reasoning.append(delta.get('reasoning_content') or '')
            tokens.extend((choice.get('logprobs') or {}).get('content') or [])
    if not tokens:
        raise RuntimeError('The server returned no token logprobs; numerical comparison is incomplete')
    return tokens, ''.join(content), ''.join(reasoning)


def compare_sample(a, b):
    left, text_a, reasoning_a = generated(a)
    right, text_b, reasoning_b = generated(b)
    selected_diffs, top_diffs, common = [], [], 0
    candidate_sets_equal = True
    for x, y in zip(left, right):
        if token_key(x) != token_key(y):
            break
        common += 1
        selected_diffs.append(abs(float(x['logprob']) - float(y['logprob'])))
        px = {token_key(t): float(t['logprob']) for t in x.get('top_logprobs', [])}
        py = {token_key(t): float(t['logprob']) for t in y.get('top_logprobs', [])}
        candidate_sets_equal &= px.keys() == py.keys()
        top_diffs.extend(abs(px[key] - py[key]) for key in px.keys() & py.keys())
    values = [*selected_diffs, *top_diffs]
    if any(not math.isfinite(v) for v in values):
        raise RuntimeError('Nonfinite token logprobs cannot establish numerical agreement')
    return {'content_equal': text_a == text_b, 'reasoning_equal': reasoning_a == reasoning_b,
            'tokens_equal': common == len(left) == len(right),
            'common_token_prefix': common, 'stock_logprob_tokens': len(left),
            'other_logprob_tokens': len(right), 'top5_candidate_sets_equal': candidate_sets_equal,
            'max_abs_selected_logprob_diff': max(selected_diffs, default=None),
            'max_abs_common_top5_logprob_diff': max(top_diffs, default=None)}


def compare_runs(stock_dir, iron_dir):
    stock = json.loads((stock_dir / 'result.json').read_text())
    iron = json.loads((iron_dir / 'result.json').read_text())
    for report in [stock, iron]:
        if report['status'] != 'pass' or not report['extension'].get('mapped_by_server'):
            raise RuntimeError('A completed run with the selected mapped library is required')
    for key in ['model', 'backend', 'context', 'seed', 'temperature', 'max_tokens', 'prompt', 'iterations']:
        if stock[key] != iron[key]:
            raise RuntimeError('Unmatched comparison parameter: ' + key)
    if stock['extension']['library_sha256'] == iron['extension']['library_sha256']:
        raise RuntimeError('Stock and IRON point to the same binary')
    identity = lambda r: {(f['path'], f['sha256']) for f in r['model_files']}
    if not identity(stock) or identity(stock) != identity(iron):
        raise RuntimeError('Weight files changed between stock and IRON runs')
    if not iron.get('iron_dispatch_evidence'):
        raise RuntimeError('IRON completion evidence is absent')
    stock_log = (stock_dir / 'server.log').read_text()
    if 'IRON GEMM and dequant from ' in stock_log or 'IRON_DEQUANT_RETURN' in stock_log:
        raise RuntimeError('Stock run unexpectedly used IRON')
    if len(stock['samples']) != len(iron['samples']) or len(stock['samples']) < 10:
        raise RuntimeError('Both arms need at least ten completed measurements')
    for i in range(stock['iterations'] + 1):
        filename = f'request-{i:02d}.json'
        if json.loads((stock_dir / filename).read_text()) != json.loads((iron_dir / filename).read_text()):
            raise RuntimeError('Request payloads differ: ' + filename)
    if json.loads((stock_dir / 'request-01.json').read_text()) != json.loads((stock_dir / 'request-repeat-first.json').read_text()):
        raise RuntimeError('Stock repeat does not calibrate the same request')
    calibration = compare_sample(stock['samples'][0], stock['repeat_first'])
    paired = [compare_sample(a, b) for a, b in zip(stock['samples'], iron['samples'])]
    def agrees(row):
        if not all(row[k] for k in ['content_equal', 'reasoning_equal', 'tokens_equal', 'top5_candidate_sets_equal']):
            return False
        for key in ['max_abs_selected_logprob_diff', 'max_abs_common_top5_logprob_diff']:
            if row[key] is None or calibration[key] is None or row[key] > calibration[key]:
                return False
        return True
    metrics = {}
    for key in stock['summary']:
        a, b = stock['summary'][key]['median'], iron['summary'][key]['median']
        metrics[key] = {'stock_median': a, 'iron_median': b, 'iron_over_stock': b / a}
    return {'status': 'comparison_complete', 'model': stock['model'],
            'stock_result': str(stock_dir / 'result.json'), 'iron_result': str(iron_dir / 'result.json'),
            'integration_evidence': 'pass',
            'numerical_assessment': 'within_observed_stock_repeat' if all(agrees(r) for r in paired)
                                    and all(calibration[k] for k in ['content_equal', 'reasoning_equal',
                                                                    'tokens_equal', 'top5_candidate_sets_equal']) else 'review_required',
            'calibration': calibration, 'paired_samples': paired, 'metrics': metrics,
            'memory': {'stock': stock['memory'], 'iron': iron['memory']},
            'limitations': ['Logprobs are normalized selected/top-five probabilities, not full raw logits.',
                           'Only common token prefixes are numerically compared after divergence.',
                           'The acceptance envelope is the measured stock repeat, without an invented error tolerance.',
                           'The overridden operators cover prefill; decode remains on the existing engine path.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if baseline.version('fastflow-sdk') != '0.1.0':
        raise RuntimeError('Use the pinned fastflow-sdk==0.1.0 environment')
    stock = BUILD / 'stock-bundle/extension.json'
    iron = BUILD / 'engine/bundle/extension.json'
    out = ROOT / 'artifacts/p0' / dt.datetime.now(dt.timezone.utc).strftime('gemma-compare-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    print('Comparison evidence:', out, flush=True)
    report = {'status': 'preparing', 'hardware_dispatch': False, 'model': MODEL}
    env = dict(os.environ, FLM_DISABLE_UPDATE_CHECK='1', FLM_MODEL_PATH=str(ROOT / 'artifacts/models'))
    cli = [str(ROOT / '.venv/bin/flm')]
    try:
        built = json.loads((BUILD / 'result.json').read_text()) if (BUILD / 'result.json').exists() else {}
        if built.get('status') != 'extension_built' or not built.get('trace_hooks'):
            subprocess.run([sys.executable, str(ROOT / 'scripts/build-p0-override.py'), '--trace-hooks'], check=True)
        stock_build = json.loads((BUILD / 'stock-build.json').read_text()) if (BUILD / 'stock-build.json').exists() else {}
        if stock_build.get('status') != 'stock_extension_built':
            subprocess.run([sys.executable, str(ROOT / 'scripts/build-p0-override.py'), '--stock'], check=True)
        report['libraries'] = {}
        for name, manifest in [('stock', stock), ('iron', iron)]:
            metadata = json.loads(manifest.read_text())
            library = (manifest.parent / metadata['library']).resolve()
            raw = library.read_bytes()
            if name == 'iron' and (b'IRON_DEQUANT_RETURN' not in raw or b'IRON_Q_PROJ_RETURN' not in raw):
                raise RuntimeError('The selected IRON binary lacks the completion markers; rebuild --trace-hooks')
            if name == 'stock' and b'IRON_DEQUANT_RETURN' in raw:
                raise RuntimeError('The stock binary contains IRON tracing; rebuild --stock')
            comments = subprocess.check_output(['readelf', '-p', '.comment', str(library)], text=True)
            compilers = sorted(set(re.findall(r'GCC: \(GNU\) ([^\n]+)', comments)))
            if not compilers:
                raise RuntimeError('Could not identify the GCC used to build ' + name)
            report['libraries'][name] = {'manifest': str(manifest), 'library': str(library),
                                        'sha256': hashlib.sha256(raw).hexdigest(), 'gcc_versions': compilers}
            proc = subprocess.run(cli + ['--model-extension', str(manifest), 'list', '--json'],
                                  env=env, capture_output=True, text=True, timeout=30, check=True)
            _, record = baseline.select_backend(json.loads(proc.stdout), MODEL)
            report['catalog_' + name] = record
        if report['catalog_stock'] != report['catalog_iron']:
            raise RuntimeError('Stock and IRON catalog records differ')
        if report['libraries']['stock']['gcc_versions'] != report['libraries']['iron']['gcc_versions']:
            raise RuntimeError('Stock and IRON were built with different GCC versions')
        available = baseline.counters('/proc/meminfo', {'MemAvailable'})['MemAvailable']
        report['memory_budget'] = memory_budget(available, record['footprint'])
        print(f'Memory: {available / 1024**2:.2f} GiB available; planning floor '
              f'{report["memory_budget"]["required_kib"] / 1024**2:.2f} GiB', flush=True)
        if args.prepare_only:
            report['status'] = 'prepared'
            return
        if not Path('/dev/accel/accel0').is_char_device():
            raise RuntimeError('Run this command in the host terminal with /dev/accel/accel0')
        command = cli + ['--model-extension', str(stock), 'pull', MODEL]
        print('Checking/downloading Gemma E2B once; see pull.log', flush=True)
        with (out / 'pull.log').open('w') as log:
            proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                if proc.wait(timeout=1800):
                    raise RuntimeError('Gemma pull failed; see ' + str(out / 'pull.log'))
            finally:
                if proc.poll() is None:
                    baseline.stop_process(proc)
        for name, manifest in [('stock', stock), ('iron', iron)]:
            time.sleep(1)
            available = baseline.counters('/proc/meminfo', {'MemAvailable'})['MemAvailable']
            report['memory_budget_' + name] = memory_budget(available, record['footprint'])
            print('Running arm:', name, flush=True)
            options = ['--model', MODEL, '--model-extension', str(manifest),
                       '--output-dir', str(out / name), '--skip-pull', '--logprobs']
            options += ['--repeat-first'] if name == 'stock' else ['--require-iron']
            baseline.main(options)
            report['hardware_dispatch'] = True
        report.update(compare_runs(out / 'stock', out / 'iron'))
        print('Numerical assessment:', report['numerical_assessment'], flush=True)
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        (out / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Report:', out / 'comparison.json', flush=True)


if __name__ == '__main__':
    main()
