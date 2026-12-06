#!/usr/bin/env python3
"""P4.3: paired RAM and speed for the same Gemma E2B request on three FastFlowLM arms.

Arms (sequential, same prompt/seed/context/max_tokens, warmup + N measured requests):
  q4nx        original Q4NX checkpoint (P0 SDK example extension)
  embeddings  Q5_K GGUF embeddings, Q4NX projections/head (P4 embedding extension)
  gguf        whole GGUF text model, GEMV single-token decode (P4.1 extension)
Memory: peak tree PSS sampled each second, split into Pss_Anon / Pss_File / Pss_Shmem,
plus the drop of system MemAvailable during the run.
"""
import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts')]
import p0_baseline as baseline

MODEL = 'gemma4-open-it:e2b'
COMPLETE = ROOT / 'artifacts/p4/complete-model'
ARMS = {
    'q4nx': ROOT / 'artifacts/p0/gemma4-gemm-dequant/engine/bundle/extension.json',
    'embeddings': ROOT / 'artifacts/p4/engine-embeddings/bundle/extension.json',
    'gguf': ROOT / 'artifacts/p4/gemv-decode/engine/bundle/extension.json',
}


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): digest.update(chunk)
    return digest.hexdigest()


@contextlib.contextmanager
def environment(values):
    old = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v


def check_build(arm):
    """Refuse a stale build: the arm must run the sources it was built from."""
    build_dir = {'embeddings': ROOT / 'artifacts/p4/engine-embeddings', 'gguf': ROOT / 'artifacts/p4/gemv-decode/engine'}.get(arm)
    if build_dir is None: return None
    build = json.loads((build_dir / 'build.json').read_text())
    for group in ['source_sha256', 'asset_sha256']:
        for name, digest in build.get(group, {}).items():
            if sha(ROOT / name) != digest: raise ValueError('%s: built file changed: %s' % (arm, name))
    if sha(build['library']) != build['library_SHA256']: raise ValueError(arm + ': library changed')
    return build['status']


def memavailable_drop(path):
    values = [json.loads(line)['memory_kib'].get('MemAvailable') for line in path.read_text().splitlines() if line.strip()]
    values = [v for v in values if v]
    return (values[0] - min(values)) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', default='q4nx,embeddings,gguf')
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--max-tokens', type=int, default=128)
    args = parser.parse_args()
    arms = args.arms.split(',')
    source = json.loads((COMPLETE / 'result.json').read_text())
    checkpoint = Path(source['checkpoint'])
    out = ROOT / 'artifacts/p4/paired' / dt.datetime.now(dt.timezone.utc).strftime('run-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    report = {'status': 'running', 'model': MODEL, 'prompt': baseline.PROMPT, 'iterations': args.iterations,
              'max_tokens': args.max_tokens, 'context': 2048, 'arms': {},
              'limits': ['Sequential arms on one machine, not interleaved; background load can differ between arms.',
                         'Peak PSS is sampled once per second; it is not an exact peak.',
                         'Different weights per arm: Q4NX vs GGUF IQ2_XXS mix, so outputs are not expected to match.']}
    save = lambda: (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    try:
        if sha(checkpoint) != source['publisher_SHA256']: raise ValueError('GGUF differs from publisher hash')
        for arm in arms:
            status = check_build(arm)
            env = {'FLM_P4_GGUF_MODEL': None, 'FLM_P4_GGUF_INDEX': None, 'FLM_P4_EMBED_CAPTURE': None, 'FLM_P4_FULL_DIAGNOSTIC': None}
            if arm in ('embeddings', 'gguf'):
                env.update(FLM_P4_GGUF_MODEL=checkpoint, FLM_P4_GGUF_INDEX=COMPLETE / 'model-index.json')
            if arm == 'gguf': env['FLM_P4_FULL_DIAGNOSTIC'] = out / 'gguf-diagnostic'; env['OMP_WAIT_POLICY'] = 'passive'
            print('arm', arm, flush=True)
            with environment(env):
                baseline.main(['--model', MODEL, '--model-extension', str(ARMS[arm]), '--iterations', str(args.iterations),
                               '--max-tokens', str(args.max_tokens), '--context', '2048', '--skip-pull',
                               '--output-dir', str(out / arm)])
            result = json.loads((out / arm / 'result.json').read_text())
            if result['status'] != 'pass' or not result['extension'].get('mapped_by_server'):
                raise ValueError(arm + ' did not finish with its extension mapped')
            samples = result['samples']
            report['arms'][arm] = {'extension': str(ARMS[arm]), 'build_status': status,
                                   'library_sha256': result['extension']['library_sha256'],
                                   'summary': result['summary'], 'memory': result['memory'],
                                   'memavailable_drop_kib': memavailable_drop(out / arm / 'memory.jsonl'),
                                   'completion_tokens': [s['usage']['completion_tokens'] for s in samples],
                                   'first_output': ''.join(c.get('delta', {}).get('content') or ''
                                                           for e in samples[0]['events'] for c in e.get('choices', []))}
            save()
        if 'q4nx' in report['arms']:
            base = report['arms']['q4nx']
            for arm, data in report['arms'].items():
                data['pss_vs_q4nx_percent'] = 100 * (data['memory']['peak_server_tree_pss_kib'] / base['memory']['peak_server_tree_pss_kib'] - 1)
                data['decode_vs_q4nx_percent'] = 100 * (data['summary']['decoding_speed_tps']['median'] /
                                                        base['summary']['decoding_speed_tps']['median'] - 1)
        report['status'] = 'measured'
    except BaseException as error:
        report.update(status='failed', error=repr(error)); raise
    finally:
        save(); print('Evidence:', out / 'result.json', flush=True)
        for arm, data in report['arms'].items():
            m = data['memory']
            print('%-10s decode=%.2f tok/s ttft=%.2fs pss=%.2f GiB split=%s memavail_drop=%s' % (
                arm, data['summary']['decoding_speed_tps']['median'], data['summary']['client_ttft_s']['median'],
                m['peak_server_tree_pss_kib'] / 2**20, m.get('peak_server_tree_pss_split_kib'), data['memavailable_drop_kib']), flush=True)


if __name__ == '__main__':
    main()
