#!/usr/bin/env python3
"""P7: whole-GGUF generation through the fused NPU decode layer (IQ2P blocks).

Same server collector as P4/P4.1 (scripts/p0_baseline.py): one warmup request,
greedy, logprobs, RSS/PSS samples. Evidence: artifacts/p7/engine/run-*/result.json.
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

BUILD = ROOT / 'artifacts/p7/engine-compact'


def timings(log):
    return [dict((k, float(v)) for k, v in re.findall(r'(\w+)=([0-9.]+)', line.split(' TIME ', 1)[1]))
            for line in log.splitlines() if '[P7]' in line and ' TIME ' in line]


def main(argv=None):
    global BUILD
    os.environ.setdefault('OMP_WAIT_POLICY', 'passive')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', type=int, default=32)
    parser.add_argument('--prompt', help='User prompt (default: the P4 square(x) request)')
    parser.add_argument('--iterations', type=int, default=1, help='Measured requests after the warmup')
    parser.add_argument('--repeat-first', action='store_true', help='Repeat trial 1 to check determinism')
    parser.add_argument('--build', type=Path, default=BUILD, help='P7 engine directory (default: compact blocks)')
    args = parser.parse_args(argv)
    BUILD = args.build
    build = json.loads((BUILD / 'build.json').read_text())
    if build['status'] != 'p7_engine_built_native_validation_pending': raise ValueError('Build the P7 engine first')
    for name, digest in {**build['source_sha256'], **build['asset_sha256']}.items():
        if file_sha(ROOT / name) != digest: raise ValueError('Built source/asset changed: ' + name)
    if file_sha(build['library']) != build['library_SHA256']: raise ValueError('P7 library changed')
    weights = Path(build['weights_dir'])
    for name, size in build['weights_manifest']['sizes'].items():
        if (weights / name).stat().st_size != size: raise ValueError('P7 layer blob changed: ' + name)
    complete = ROOT / 'artifacts/p4/complete-model'; source = json.loads((complete / 'result.json').read_text())
    checkpoint = Path(source['checkpoint'])
    out = BUILD / dt.datetime.now(dt.timezone.utc).strftime('run-%Y%m%dT%H%M%S.%fZ'); out.mkdir()
    report = {'status': 'running', 'all_language_weights_source': 'GGUF (layers transcoded losslessly to IQ2P)',
              'GGUF_publisher_SHA256': source['publisher_SHA256'], 'library_SHA256': build['library_SHA256'],
              'decode_path': 'embedding Q5_K (CPU) -> 35 fused NPU decode layers (one runlist) -> Q5_K head (CPU, AVX-512)',
              'prompt_path': 'one token at a time through the same fused layers',
              'limits': ['Layer weights occupy ~5 bits per weight in RAM (5120-byte blocks, as Q4NX), not GGUF size.',
                         'Activations are BF16 between operators, as in FastFlowLM; the NPU fp32 accumulation rounds ties '
                         'differently from the numpy model in ~3% of additions (rare 1-77 ulp output differences).']}
    previous_prompt = baseline.PROMPT
    try:
        baseline.PROMPT = (args.prompt + '\n') if args.prompt else 'Write a Python function square(x) that returns x*x. Output only code.\n'
        with environment({'FLM_P4_GGUF_MODEL': checkpoint, 'FLM_P4_GGUF_INDEX': complete / 'model-index.json',
                          'FLM_P4_EMBED_CAPTURE': None, 'FLM_P7_WEIGHTS': weights}):
            baseline.main(['--model', 'gemma4-open-it:e2b', '--model-extension', str(BUILD / 'bundle/extension.json'),
                           '--iterations', str(args.iterations), '--max-tokens', str(args.tokens), '--context', '2048',
                           '--skip-pull', '--logprobs', '--output-dir', str(out / 'engine')] + (['--repeat-first'] if args.repeat_first else []), diagnostic_only=True)
        engine = json.loads((out / 'engine/result.json').read_text())
        if engine['status'] != 'pass' or not engine['extension'].get('mapped_by_server'):
            raise ValueError('P7 generation did not complete in the selected extension')
        if engine['extension']['library_sha256'] != build['library_SHA256']: raise ValueError('Unexpected model library')
        log = (out / 'engine/server.log').read_text(errors='replace')
        if 'WEIGHTS_LOADED layers=35' not in log: raise ValueError('Missing P7 weight evidence')
        samples = [engine['warmup'], *engine['samples']]
        outputs = []
        for sample in samples:
            content = []
            for event in sample['events']:
                for choice in event.get('choices', []):
                    content.append(choice.get('delta', {}).get('content') or '')
                    for item in (choice.get('logprobs') or {}).get('content') or []:
                        if not math.isfinite(float(item['logprob'])): raise ValueError('Nonfinite model logprob')
            outputs.append(''.join(content))
        times = timings(log)
        if args.repeat_first:
            seq = lambda sample: [(i['token'], i['logprob']) for e in sample['events'] for c in e.get('choices', [])
                                  for i in (c.get('logprobs') or {}).get('content') or []]
            report['repeat_identical_to_trial_1'] = seq(engine['repeat_first']) == seq(engine['samples'][0])
            print('repeat of trial 1 identical (tokens and logprobs):', report['repeat_identical_to_trial_1'])
        decode = [t for t in times if t.get('prompt_tokens', 0) == 0]
        report.update(status='p7_generation_pass', hardware_dispatch=True, outputs=outputs, memory=engine['memory'],
                      summary=engine['summary'], per_token_timing_ms=times,
                      generated_tokens=sum(s['usage']['completion_tokens'] for s in samples))
        if decode:
            for key in ('embed_ms', 'layers_ms', 'head_ms'):
                vals = sorted(t[key] for t in decode); report.setdefault('decode_median_ms', {})[key] = vals[len(vals) // 2]
        for i, text in enumerate(outputs): print('output %d: %r' % (i, text))
        print('summary:', json.dumps(engine['summary']))
        print('decode median ms:', report.get('decode_median_ms'))
    except BaseException as error:
        report.update(status='failed', error=str(error)); raise
    finally:
        baseline.PROMPT = previous_prompt
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n'); print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    main()
