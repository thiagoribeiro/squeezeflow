#!/usr/bin/env python3
"""P4.2: compare a FastFlowLM GGUF run with llama.cpp (CPU, pinned b9fcf77) on the same GGUF.

The reference is teacher-forced on the NPU's own tokens: at every position it sees the
same prefix as the NPU did, so agreement is measured per position, not only up to the
first divergence. Requests reproduce the P0 baseline payload (system "Trial NNNN. ...",
think disabled, greedy).
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
LLAMA = ROOT / 'upstream/llama.cpp'
SERVER = LLAMA / 'build/bin/llama-server'
COMMIT = 'b9fcf77a499205b15bed35b7b2f3495571bca8cf'
TOP = 10


def post(url, body):
    request = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=3600) as response:
        return json.load(response)


def npu_tokens(sample):
    out = []
    for event in sample['events']:
        for choice in event.get('choices', []):
            for item in (choice.get('logprobs') or {}).get('content') or []:
                # FLM reports bytes=null for special tokens (e.g. end of turn); keep the text.
                raw = bytes(item['bytes']) if item.get('bytes') is not None else item['token'].encode()
                out.append({'bytes': raw, 'logprob': item['logprob'], 'special': item.get('bytes') is None})
    return out


def template(system, user):
    # Same text the FLM Gemma 4 template renders with think=false (checked: 44 tokens for the P4.1 prompt).
    return f'<bos><|turn>system\n{system.strip()}<turn|>\n<|turn>user\n{user.strip()}<turn|>\n<|turn>model\n'


def compare(url, prompt_ids, npu):
    """Teacher-forced comparison: returns one record per NPU position."""
    ids, records, i = list(prompt_ids), [], 0
    while i < len(npu):
        reply = post(url + '/completion', {'prompt': ids, 'n_predict': len(npu) - i, 'n_probs': TOP, 'temperature': 0,
                                           'top_k': 1, 'cache_prompt': True, 'post_sampling_probs': False})
        probs = reply['completion_probabilities']
        if not probs: raise RuntimeError('llama.cpp returned no tokens at position %d' % i)
        for step in probs:
            want = npu[i]
            ref_bytes = bytes(step['bytes'])
            ref_top = [(bytes(t['bytes']), t['logprob'], t['id']) for t in step['top_logprobs']]
            same_token = [t for t in ref_top if t[0] == want['bytes']]
            record = {'position': i, 'agree': ref_bytes == want['bytes'],
                      'npu_token': want['bytes'].decode('utf-8', 'replace'), 'ref_token': ref_bytes.decode('utf-8', 'replace'),
                      'npu_logprob': want['logprob'], 'ref_logprob_of_npu_token': same_token[0][1] if same_token else None,
                      'ref_top1_logprob': ref_top[0][1],
                      'ref_margin': ref_top[0][1] - ref_top[1][1] if len(ref_top) > 1 else None,
                      'npu_rank_in_ref': next((r for r, t in enumerate(ref_top) if t[0] == want['bytes']), None)}
            records.append(record)
            i += 1
            if record['agree']:
                ids.append(step['id'])
                if i == len(npu): break
                continue
            # Force the NPU's token and restart from there.
            if same_token: forced = same_token[0][2]
            else:
                forced_ids = post(url + '/tokenize', {'content': want['bytes'].decode('utf-8', 'replace'),
                                                      'add_special': False, 'parse_special': True})['tokens']
                if len(forced_ids) != 1: raise RuntimeError('Cannot map NPU token at %d to one id' % (i - 1))
                forced = forced_ids[0]
            ids.append(forced)
            break
    return records


def summary(records):
    n = len(records)
    agree = sum(r['agree'] for r in records)
    diffs = [abs(r['npu_logprob'] - r['ref_logprob_of_npu_token']) for r in records if r['ref_logprob_of_npu_token'] is not None]
    mismatches = [r for r in records if not r['agree']]
    diffs_sorted = sorted(diffs)
    return {'positions': n, 'argmax_agreement': agree, 'argmax_agreement_rate': agree / n if n else None,
            'first_divergence': mismatches[0]['position'] if mismatches else None,
            'npu_token_outside_ref_top%d' % TOP: sum(r['npu_rank_in_ref'] is None for r in records),
            'divergence_ref_margins': [round(r['ref_margin'], 4) for r in mismatches if r['ref_margin'] is not None],
            'logprob_abs_diff_median': diffs_sorted[len(diffs_sorted) // 2] if diffs else None,
            'logprob_abs_diff_p95': diffs_sorted[int(len(diffs_sorted) * 0.95)] if diffs else None,
            'logprob_abs_diff_max': diffs_sorted[-1] if diffs else None}


def free_generation(url, system, user, n):
    reply = post(url + '/v1/chat/completions', {'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                                                'temperature': 0, 'seed': 42, 'max_tokens': n,
                                                'chat_template_kwargs': {'enable_thinking': False}})
    return reply['choices'][0]['message']['content'], reply.get('timings', {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', help='FastFlowLM run directories (run-*/ with engine/result.json)')
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--port', type=int, default=18089)
    args = parser.parse_args()
    head = subprocess.run(['git', '-C', str(LLAMA), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    if head != COMMIT: raise ValueError('llama.cpp is not at the pinned commit: ' + head)
    source = json.loads((ROOT / 'artifacts/p4/complete-model/result.json').read_text())
    checkpoint = Path(source['checkpoint'])
    out = ROOT / 'artifacts/p4/reference' / dt.datetime.now(dt.timezone.utc).strftime('run-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    report = {'status': 'running', 'reference': 'llama.cpp CPU ' + COMMIT, 'GGUF': str(checkpoint),
              'GGUF_SHA256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(), 'method':
              'teacher-forced greedy: reference sees the NPU prefix at every position; logprobs compared for the NPU token',
              'comparisons': []}
    if report['GGUF_SHA256'] != source['publisher_SHA256']: raise ValueError('GGUF differs from publisher hash')
    url = 'http://127.0.0.1:%d' % args.port
    log = (out / 'llama-server.log').open('w')
    server = subprocess.Popen([str(SERVER), '-m', str(checkpoint), '-c', '4096', '-t', str(args.threads), '--port', str(args.port),
                               '--no-warmup', '-np', '1'], stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen(url + '/health', timeout=2); break
            except Exception: time.sleep(1)
        for run_dir in (Path(r).resolve() for r in args.runs):
            engine = json.loads((run_dir / 'engine/result.json').read_text())
            user = engine['prompt']
            for trial, sample in enumerate([engine['warmup'], *engine['samples']]):
                system = 'Trial %04d. You are a Python coding assistant.' % trial
                npu = npu_tokens(sample)
                prompt_ids = post(url + '/tokenize', {'content': template(system, user), 'add_special': False, 'parse_special': True})['tokens']
                if len(prompt_ids) != sample['usage']['prompt_tokens']:
                    raise ValueError('Prompt token count differs: %d vs NPU %d' % (len(prompt_ids), sample['usage']['prompt_tokens']))
                records = compare(url, prompt_ids, npu)
                text, timings = free_generation(url, system, user, len(npu))
                entry = {'run': str(run_dir.relative_to(ROOT)), 'trial': trial, 'prompt_tokens': len(prompt_ids),
                         'summary': summary(records), 'reference_free_greedy_text': text,
                         'reference_decode_tps': timings.get('predicted_per_second'),
                         'npu_text': b''.join(t['bytes'] for t in npu).decode('utf-8', 'replace')}
                (out / ('positions-%s-%d.json' % (run_dir.name, trial))).write_text(json.dumps(records, indent=1) + '\n')
                report['comparisons'].append(entry)
                print(run_dir.name, trial, json.dumps(entry['summary']), flush=True)
                (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        report['status'] = 'compared'
    except BaseException as error:
        report.update(status='failed', error=repr(error)); raise
    finally:
        server.terminate(); server.wait(timeout=30)
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out / 'result.json', flush=True)


if __name__ == '__main__':
    sys.exit(main())
