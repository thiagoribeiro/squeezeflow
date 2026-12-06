#!/usr/bin/env python3
"""P8.0: measurements that decide the P8 plan (docs/P8-PLANO.md).

energy       SoC power (amdgpu hwmon "PPT", readable without root) sampled at 20 Hz
             during a P7.1 generation (NPU layers + CPU head) and a llama.cpp CPU
             generation, with the same GGUF, prompt, system message and greedy decoding.
             Reports mean W and J/token in the decode window (first token -> end), total
             and above idle. PPT is the SoC package power reported by the SMU; DRAM power
             is not included.
concurrency  CPU read bandwidth alone vs while the NPU decodes, and the NPU layer time
             (P7 server timing) with and without a CPU bandwidth load: whether CPU and
             NPU together read memory faster than the CPU alone (P8 idea 2a).

Evidence: artifacts/p8/<mode>/run-*/result.json.
"""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts')]
import p0_baseline as baseline
import p7_run

LLAMA_SERVER = ROOT / 'upstream/llama.cpp/build/bin/llama-server'
PROMPT = 'Explain in detail how a CPU cache works.'
SYSTEM = 'Trial 0001. You are a Python coding assistant.'  # the P0 payload of the measured trial
GGUF = ROOT / 'artifacts/p4/complete-model/Gemma-4-E2B-it-IQ2_XXS.gguf'


def hwmon(name, label=None):
    for h in sorted(Path('/sys/class/hwmon').iterdir()):
        if (h / 'name').read_text().strip() == name:
            if label is None or (h / 'power1_label').exists() and (h / 'power1_label').read_text().strip() == label:
                return h
    raise FileNotFoundError('hwmon ' + name)


def temperatures():
    out = {}
    for h in Path('/sys/class/hwmon').iterdir():
        for t in h.glob('temp*_input'):
            try: out['%s/%s' % ((h / 'name').read_text().strip(), t.name)] = int(t.read_text()) / 1000
            except OSError: pass
    return out


class Power:
    """Background sampler of the SoC PPT power, (perf_counter, watts)."""
    def __init__(self, period=0.05):
        self.path = hwmon('amdgpu', 'PPT') / 'power1_input'
        self.period, self.samples, self.stop = period, [], threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            self.samples.append((time.perf_counter(), int(self.path.read_text()) / 1e6))
            time.sleep(self.period)

    def __enter__(self): self.thread.start(); return self
    def __exit__(self, *a): self.stop.set(); self.thread.join()

    def mean(self, t0, t1):
        values = [w for t, w in self.samples if t0 <= t <= t1]
        if len(values) < 5: raise ValueError('Too few power samples in window (%d)' % len(values))
        return statistics.fmean(values), len(values)


def idle(power, seconds):
    t0 = time.perf_counter(); time.sleep(seconds)
    return power.mean(t0, time.perf_counter())[0]


def windows_from_baseline():
    """Wrap p0_baseline.consume_stream to keep absolute request/first-token/end times."""
    windows, original = [], baseline.consume_stream
    def wrapped(response, started):
        result = original(response, started)
        windows.append({'start': started, 'first': started + result['client_ttft_s'], 'end': time.perf_counter(),
                        'completion_tokens': result['usage']['completion_tokens']})
        return result
    baseline.consume_stream = wrapped
    return windows, original


def arm_metrics(power, window, idle_w):
    tokens = window['completion_tokens'] - 1  # tokens after the first one
    decode_s = window['end'] - window['first']
    decode_w, n = power.mean(window['first'], window['end'])
    prefill_w, _ = power.mean(window['start'], window['first']) if window['first'] - window['start'] > 0.3 else (None, 0)
    tps = tokens / decode_s
    return {'decode_tokens': tokens, 'decode_s': decode_s, 'decode_tps': tps, 'decode_mean_W': decode_w, 'power_samples': n,
            'J_per_token': decode_w / tps, 'J_per_token_above_idle': (decode_w - idle_w) / tps,
            'prefill_s': window['first'] - window['start'], 'prefill_mean_W': prefill_w}


def newest_run(build):
    return max(build.glob('run-*'), key=lambda p: p.name)


def run_p7(tokens):
    windows, original = windows_from_baseline()
    try:
        p7_run.main(['--tokens', str(tokens), '--prompt', PROMPT])
    finally:
        baseline.consume_stream = original
    run = newest_run(p7_run.BUILD)
    return windows, run, json.loads((run / 'result.json').read_text())


def stream_llama(url, tokens):
    body = {'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': PROMPT + '\n'}],
            'temperature': 0, 'seed': 42, 'max_tokens': tokens, 'stream': True, 'stream_options': {'include_usage': True},
            'chat_template_kwargs': {'enable_thinking': False}}
    request = urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    started, first, usage, timings, text = time.perf_counter(), None, None, None, []
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            line = line.decode().strip()
            if not line.startswith('data:') or line[5:].strip() == '[DONE]': continue
            event = json.loads(line[5:])
            for choice in event.get('choices', []):
                piece = (choice.get('delta') or {}).get('content')
                if piece:
                    text.append(piece)
                    if first is None: first = time.perf_counter()
            usage = event.get('usage') or usage
            timings = event.get('timings') or timings
    return {'start': started, 'first': first, 'end': time.perf_counter(), 'completion_tokens': usage['completion_tokens']}, timings, ''.join(text)


def run_llama(power, tokens, threads, port=18090):
    url = 'http://127.0.0.1:%d' % port
    log = (OUT / 'llama-server.log').open('w')
    server = subprocess.Popen([str(LLAMA_SERVER), '-m', str(GGUF), '-c', '2048', '-t', str(threads), '--port', str(port),
                               '-np', '1'], stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            try: urllib.request.urlopen(url + '/health', timeout=2); break
            except Exception: time.sleep(1)
        stream_llama(url, 8)  # warmup
        time.sleep(2)
        return stream_llama(url, tokens)
    finally:
        server.terminate(); server.wait(timeout=30)


def energy(args, report):
    with Power() as power:
        report['temperatures_start'] = temperatures()
        report['idle_W_before_npu'] = idle_npu = idle(power, args.idle)
        windows, run, p7 = run_p7(args.tokens)
        report['npu'] = {'run': str(run.relative_to(ROOT)), 'engine_decode_median_ms': p7.get('decode_median_ms'),
                         'output': p7['outputs'][-1], **arm_metrics(power, windows[-1], idle_npu)}
        report['temperatures_after_npu'] = temperatures()
        time.sleep(args.pause)
        report['idle_W_before_cpu'] = idle_cpu = idle(power, args.idle)
        window, timings, text = run_llama(power, args.tokens, args.threads)
        report['cpu'] = {'reference': 'llama.cpp CPU b9fcf77, %d threads' % args.threads, 'llama_timings': timings,
                         'output': text, **arm_metrics(power, window, idle_cpu)}
        report['temperatures_after_cpu'] = temperatures()
    n, c = report['npu'], report['cpu']
    report['ratio_cpu_over_npu'] = {'J_per_token': c['J_per_token'] / n['J_per_token'],
                                    'J_per_token_above_idle': c['J_per_token_above_idle'] / n['J_per_token_above_idle'],
                                    'decode_tps_npu_over_cpu': n['decode_tps'] / c['decode_tps']}
    for arm in ('npu', 'cpu'):
        a = report[arm]
        print('%s: %.1f tok/s, %.2f W, %.3f J/token (%.3f above idle)' % (arm, a['decode_tps'], a['decode_mean_W'],
              a['J_per_token'], a['J_per_token_above_idle']), flush=True)


def bandwidth(binary, threads, seconds):
    out = subprocess.run([str(binary), str(GGUF), str(threads), str(seconds)], capture_output=True, text=True, check=True).stdout
    return [float(line.split()[1]) for line in out.splitlines()][1:]  # first pass warms the mapping


def concurrency(args, report):
    binary = ROOT / 'artifacts/p8/bin/p8_bw'
    binary.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['g++', '-O3', '-march=native', '-fopenmp', '-o', str(binary), str(ROOT / 'scripts/p8_bw.cc')], check=True)
    alone = {t: bandwidth(binary, t, 6) for t in (4, 8)}
    report['cpu_bw_alone_GBps'] = {t: {'median': statistics.median(v), 'passes': len(v)} for t, v in alone.items()}
    _, run, p7 = run_p7(args.tokens)
    report['npu_alone'] = {'run': str(run.relative_to(ROOT)), 'decode_median_ms': p7['decode_median_ms'],
                           'decode_tps': p7['summary']['decoding_speed_tps']['median']}
    time.sleep(args.pause)
    # A file, not a pipe: nobody reads while the P7 run goes on, and a full pipe would stall the load.
    trace = OUT / 'cpu-load.txt'
    with trace.open('w') as sink:
        load = subprocess.Popen([str(binary), str(GGUF), str(args.load_threads), '600'], stdout=sink)
        started = time.perf_counter()
        try:
            windows, run, p7 = run_p7(args.tokens)
        finally:
            load.terminate(); load.wait()
    lines = trace.read_text().splitlines()
    passes = [(started + float(t), float(g)) for t, g in (l.split() for l in lines)]
    w = windows[-1]
    during = [g for t, g in passes if w['first'] <= t <= w['end']]
    report['npu_with_cpu_load'] = {'run': str(run.relative_to(ROOT)), 'load_threads': args.load_threads,
                                   'decode_median_ms': p7['decode_median_ms'],
                                   'decode_tps': p7['summary']['decoding_speed_tps']['median'],
                                   'cpu_bw_during_decode_GBps': {'median': statistics.median(during) if during else None,
                                                                 'passes': len(during)}}
    a, b = report['npu_alone']['decode_median_ms'], report['npu_with_cpu_load']['decode_median_ms']
    print('CPU bw alone (4/8 thr): %.1f / %.1f GB/s' % (report['cpu_bw_alone_GBps'][4]['median'], report['cpu_bw_alone_GBps'][8]['median']))
    print('NPU layers alone %.2f ms, with %d-thread CPU load %.2f ms; CPU bw during decode %s GB/s' % (
        a['layers_ms'], args.load_threads, b['layers_ms'], report['npu_with_cpu_load']['cpu_bw_during_decode_GBps']['median']))


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=['energy', 'concurrency'])
    parser.add_argument('--tokens', type=int, default=192)
    parser.add_argument('--threads', type=int, default=6, help='llama.cpp threads (as the P4.2 reference)')
    parser.add_argument('--load-threads', type=int, default=4)
    parser.add_argument('--idle', type=float, default=15)
    parser.add_argument('--pause', type=float, default=20)
    args = parser.parse_args()
    OUT = ROOT / 'artifacts/p8' / args.mode / dt.datetime.now(dt.timezone.utc).strftime('run-%Y%m%dT%H%M%S.%fZ')
    OUT.mkdir(parents=True)
    report = {'status': 'running', 'mode': args.mode, 'args': vars(args), 'prompt': PROMPT, 'system': SYSTEM}
    try:
        (energy if args.mode == 'energy' else concurrency)(args, report)
        report['status'] = 'measured'
    except BaseException as error:
        report.update(status='failed', error=repr(error)); raise
    finally:
        (OUT / 'result.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
        print('Evidence:', OUT / 'result.json', flush=True)


if __name__ == '__main__':
    main()
