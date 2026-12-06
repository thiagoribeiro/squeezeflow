#!/usr/bin/env python3
"""P8: generation with the hybrid prompt path (artifacts/p8/engine).

Same collector as P7 (scripts/p0_baseline.py through p7_run's environment):
one warmup request, greedy, logprobs, RSS/PSS. ``--token-by-token`` sets
FLM_P8_PREFILL=0 (P7.1's prompt path in the same library), for comparison.
Evidence: artifacts/p8/engine/run-*/result.json.
"""
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts')]
from p4_prepare_model import file_sha
from p4_embedding_run import environment
import p0_baseline as baseline

BUILD = ROOT / 'artifacts/p8/engine'


def fields(line, tag):
    return dict((k, float(v)) for k, v in re.findall(r'(\w+)=([0-9.]+)', line.split(tag, 1)[1]))


def main(argv=None):
    os.environ.setdefault('OMP_WAIT_POLICY', 'passive')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', type=int, default=32)
    parser.add_argument('--prompt', help='User prompt (default: the P4 square(x) request)')
    parser.add_argument('--iterations', type=int, default=1, help='Measured requests after the warmup')
    parser.add_argument('--token-by-token', action='store_true', help="P7.1's prompt path (FLM_P8_PREFILL=0)")
    parser.add_argument('--no-spec', action='store_true', help='No prompt-lookup speculation (FLM_P8_SPEC=0)')
    args = parser.parse_args(argv)
    build = json.loads((BUILD / 'build.json').read_text())
    if build['status'] != 'p8_engine_built_native_validation_pending': raise ValueError('Build the P8 engine first')
    for name, digest in {**build['source_sha256'], **build['asset_sha256']}.items():
        if file_sha(ROOT / name) != digest: raise ValueError('Built source/asset changed: ' + name)
    if file_sha(build['library']) != build['library_SHA256']: raise ValueError('P8 library changed')
    weights = Path(build['weights_dir'])
    for name, size in build['weights_manifest']['sizes'].items():
        if (weights / name).stat().st_size != size: raise ValueError('Layer blob changed: ' + name)
    complete = ROOT / 'artifacts/p4/complete-model'; source = json.loads((complete / 'result.json').read_text())
    out = BUILD / dt.datetime.now(dt.timezone.utc).strftime('run-%Y%m%dT%H%M%S.%fZ'); out.mkdir()
    path = 'token_by_token' if args.token_by_token else 'hybrid'
    report = {'status': 'running', 'prompt_path': path, 'speculation': not (args.no_spec or args.token_by_token), 'library_SHA256': build['library_SHA256'],
              'GGUF_publisher_SHA256': source['publisher_SHA256']}
    previous_prompt = baseline.PROMPT
    try:
        baseline.PROMPT = (args.prompt + '\n') if args.prompt else 'Write a Python function square(x) that returns x*x. Output only code.\n'
        with environment({'FLM_P4_GGUF_MODEL': Path(source['checkpoint']), 'FLM_P4_GGUF_INDEX': complete / 'model-index.json',
                          'FLM_P4_EMBED_CAPTURE': None, 'FLM_P7_WEIGHTS': weights,
                          'FLM_P8_PREFILL': '0' if args.token_by_token else None,
                          'FLM_P8_SPEC': '0' if args.no_spec else None}):
            baseline.main(['--model', 'gemma4-open-it:e2b', '--model-extension', str(BUILD / 'bundle/extension.json'),
                           '--iterations', str(args.iterations), '--max-tokens', str(args.tokens), '--context', '2048',
                           '--skip-pull', '--logprobs', '--output-dir', str(out / 'engine')], diagnostic_only=True)
        engine = json.loads((out / 'engine/result.json').read_text())
        if engine['status'] != 'pass' or not engine['extension'].get('mapped_by_server'):
            raise ValueError('P8 generation did not complete in the selected extension')
        if engine['extension']['library_sha256'] != build['library_SHA256']: raise ValueError('Unexpected model library')
        log = (out / 'engine/server.log').read_text(errors='replace')
        paths = re.findall(r'PREFILL_PATH (\w+)', log)
        if not paths or paths[-1] != path: raise ValueError('Server prompt path %r, expected %r' % (paths, path))
        samples = [engine['warmup'], *engine['samples']]
        outputs, tokens = [], []
        for sample in samples:
            content, seq = [], []
            for event in sample['events']:
                for choice in event.get('choices', []):
                    content.append(choice.get('delta', {}).get('content') or '')
                    for item in (choice.get('logprobs') or {}).get('content') or []:
                        if not math.isfinite(float(item['logprob'])): raise ValueError('Nonfinite model logprob')
                        seq.append([item['token'], item['logprob']])
            outputs.append(''.join(content)); tokens.append(seq)
        prefill = [fields(l, ' PREFILL_TIME ') for l in log.splitlines() if '[P8]' in l and ' PREFILL_TIME ' in l]
        times = [fields(l, ' TIME ') for l in log.splitlines() if '[P7]' in l and ' TIME ' in l]
        first = [t for t in times if t.get('prompt_tokens', 0) > 0]
        decode = [t for t in times if t.get('prompt_tokens', 0) == 0]
        spec = [fields(l, ' SPEC ') for l in log.splitlines() if '[P8]' in l and ' SPEC ' in l]
        report.update(status='p8_generation_pass', hardware_dispatch=True, outputs=outputs, tokens_logprobs=tokens,
                      memory=engine['memory'], summary=engine['summary'], p8_prefill_timing=prefill,
                      first_token_timing_ms=first, spec_events=spec, generated_tokens=sum(s['usage']['completion_tokens'] for s in samples))
        if decode:
            for key in ('layers_ms', 'head_ms'):
                vals = sorted(t[key] for t in decode); report.setdefault('decode_median_ms', {})[key] = vals[len(vals) // 2]
        for i, text in enumerate(outputs): print('output %d: %r' % (i, text))
        print('summary:', json.dumps(engine['summary']))
        if prefill: print('P8 prefill (last):', prefill[-1])
        if first: print('first token (last):', first[-1])
        print('decode median ms:', report.get('decode_median_ms'))
        if spec: print('speculation (last):', spec[-1])
    except BaseException as error:
        report.update(status='failed', error=str(error)); raise
    finally:
        baseline.PROMPT = previous_prompt
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n'); print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    main()
