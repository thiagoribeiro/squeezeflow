#!/usr/bin/env python3
"""Measure a small NPU model through the verified FLM streaming API."""

import argparse
import datetime as dt
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import socket
import statistics
import subprocess
import threading
import time
import traceback
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PROMPT = '''Implement a Python function merge_intervals(intervals) that merges
overlapping closed integer intervals. Return a sorted list without changing
the input. Handle empty inputs, repeated intervals and intervals touching at
an endpoint. Give the function and five short assert tests. Output code only.
'''
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def select_backend(catalog, model):
    """Use the installed catalog's NPU backend, rather than a CLI example's name."""
    for record in catalog.get('models', []):
        if model not in (record.get('model'), record.get('name')):
            continue
        backend = record.get('backend')
        if backend != 'flm' or 'model.q4nx' not in record.get('files', []):
            raise RuntimeError('P0 requires catalog backend flm and model.q4nx; got ' + str(record))
        return backend, record
    raise RuntimeError('Model is absent from the installed catalog: ' + model)


def server_command(cli, model, backend, context, port):
    return cli + ['serve', model, '--backend', backend,
                  '--ctx-len', str(context), '--prefill-chunk-len', '512',
                  '--prefix-slots', '0', '--prefix-cache-mb', '0',
                  '--host', '127.0.0.1', '--port', str(port)]


def check_startup_log(path):
    for line in path.read_text(errors='replace').splitlines():
        if 'Failed to load model:' in line or 'Failed to load default model:' in line:
            raise RuntimeError('Server model initialization failed: ' + line)


def request_sample(request, error_path):
    started = time.perf_counter()
    try:
        with OPENER.open(request, timeout=180) as response:
            return consume_stream(response, started)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode('utf-8', errors='replace')
        error_path.write_text(json.dumps({'http_status': exc.code, 'url': exc.url,
                                          'response_body': body}, indent=2) + '\n')
        raise RuntimeError(f'FLM HTTP {exc.code}: {body}; evidence: {error_path}') from exc


def consume_stream(response, started):
    """Read FLM's OpenAI SSE, including its final include_usage event."""
    events, usage, first, done = [], None, None, False
    for line in response:
        line = line.decode('utf-8').strip()
        if not line.startswith('data:'):
            continue
        data = line[5:].strip()
        if data == '[DONE]':
            done = True
            break
        event = json.loads(data)
        events.append(event)
        if 'error' in event:
            raise RuntimeError('FLM stream error: ' + str(event['error']))
        for choice in event.get('choices', []):
            delta = choice.get('delta', {})
            if first is None and (delta.get('content') or delta.get('reasoning_content')):
                first = time.perf_counter() - started
        if event.get('usage') is not None:
            usage = event['usage']
    if not done or first is None or usage is None:
        raise RuntimeError('Incomplete stream: expected a token, final usage and [DONE]')
    return {'client_ttft_s': first, 'wall_s': time.perf_counter() - started,
            'usage': usage, 'events': events}


def validate_sample(sample, context):
    usage = sample['usage']
    if usage.get('max_kv_token_capacity') != context:
        raise RuntimeError('Actual KV capacity differs from requested context: ' + str(usage))
    details = usage.get('prompt_tokens_details', {})
    if details.get('cached_tokens') != 0:
        raise RuntimeError('Cached prompt tokens invalidate the full-prefill baseline')
    required = ['prompt_tokens', 'completion_tokens', 'prefill_duration_ttft',
                'decoding_duration', 'prefill_speed_tps', 'decoding_speed_tps']
    for key in required:
        value = usage.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise RuntimeError('Missing or invalid FLM metric: ' + key)


def counters(path, wanted):
    result = {}
    try:
        for line in Path(path).read_text().splitlines():
            key, value, *_ = line.replace(':', '').split()
            if key in wanted:
                result[key] = int(value)
    except (OSError, ValueError):
        pass
    return result


def environment_info():
    temperatures = {}
    for path in Path('/sys/class/hwmon').glob('hwmon*/temp*_input'):
        try:
            temperatures[str(path)] = int(path.read_text().strip())
        except (OSError, ValueError):
            pass
    governor = Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor')
    try:
        governor_name = governor.read_text().strip()
    except OSError:
        governor_name = None
    return {'kernel': platform.release(), 'python': platform.python_version(),
            'cpu_governor': governor_name,
            'temperatures_millidegrees_c': temperatures}


class MemorySampler(threading.Thread):
    """Sample the owned server process tree and system counters once per second."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path, self.pid = path, None
        self.stop_event = threading.Event()
        self.peak_rss_kib = self.peak_pss_kib = self.peak_swap_kib = 0
        # PSS split (P4.3): anonymous, file-backed (e.g. mmap of the GGUF) and shmem/DRM.
        self.peak_pss_split_kib = {'Pss_Anon': 0, 'Pss_File': 0, 'Pss_Shmem': 0}
        self.first_swap = self.last_swap = None

    def sample(self):
        queue, seen = [self.pid] if self.pid else [], set()
        rss = pss = swap = 0
        split = dict.fromkeys(self.peak_pss_split_kib, 0)
        while queue:
            pid = queue.pop()
            if pid in seen:
                continue
            seen.add(pid)
            v = counters(f'/proc/{pid}/smaps_rollup', {'Rss', 'Pss', 'Swap', *split})
            for key in split:
                split[key] += v.get(key, 0)
            rss += v.get('Rss', 0)
            pss += v.get('Pss', 0)
            swap += v.get('Swap', 0)
            try:
                queue.extend(int(p) for p in Path(f'/proc/{pid}/task/{pid}/children').read_text().split())
            except OSError:
                pass
        self.peak_rss_kib = max(self.peak_rss_kib, rss)
        self.peak_pss_kib = max(self.peak_pss_kib, pss)
        self.peak_swap_kib = max(self.peak_swap_kib, swap)
        for key, value in split.items():
            self.peak_pss_split_kib[key] = max(self.peak_pss_split_kib[key], value)
        return {'time_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                'server_tree_rss_kib': rss, 'server_tree_pss_kib': pss,
                'server_tree_pss_split_kib': split,
                'server_tree_swap_kib': swap,
                'memory_kib': counters('/proc/meminfo', {'MemAvailable', 'SwapFree'}),
                'system_swap_pages': counters('/proc/vmstat', {'pswpin', 'pswpout'})}

    def run(self):
        with self.path.open('w') as f:
            while not self.stop_event.is_set():
                sample = self.sample()
                swap = sample['system_swap_pages']
                if self.first_swap is None:
                    self.first_swap = swap
                self.last_swap = swap
                f.write(json.dumps(sample) + '\n')
                f.flush()
                self.stop_event.wait(1)


def stop_process(p):
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def summary(samples):
    def stats(values):
        return {'median': statistics.median(values),
                'p95': statistics.quantiles(values, n=100, method='inclusive')[94]}
    result = {'client_ttft_s': stats([s['client_ttft_s'] for s in samples])}
    for key in ['prefill_duration_ttft', 'decoding_duration',
                'prefill_speed_tps', 'decoding_speed_tps']:
        result[key] = stats([s['usage'][key] for s in samples])
    return result


def mapped_library(pid, library):
    """Confirm the selected extension is mapped in the owned server tree."""
    expected = str(library.resolve())
    queue, seen, matches = [pid], set(), []
    while queue:
        current = queue.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            for line in Path(f'/proc/{current}/maps').read_text().splitlines():
                fields = line.split(maxsplit=5)
                if len(fields) == 6 and fields[5].replace('\\040', ' ') == expected:
                    matches.append({'pid': current, 'path': expected})
                    break
            queue.extend(int(p) for p in Path(f'/proc/{current}/task/{current}/children').read_text().split())
        except OSError:
            continue
    if not matches:
        raise RuntimeError('Selected extension library is not mapped by the server: ' + expected)
    return matches


def iron_dispatch_evidence(log):
    if 'IRON GEMM and dequant from ' not in log:
        raise RuntimeError('IRON initialization marker is missing from the server log')
    result = {}
    for marker in ['IRON_DEQUANT_RETURN', 'IRON_Q_PROJ_RETURN']:
        states = [int(v) for v in re.findall(r'\b' + marker + r' state=(\d+)\b', log)]
        # SDK npu_utils_hrx.hpp defines ERT_CMD_STATE_COMPLETED as 4.
        if not states or any(state != 4 for state in states):
            raise RuntimeError('Missing or unsuccessful IRON dispatch: ' + marker + ' ' + str(states))
        result[marker] = states
    return result


def parse_args(argv=None, *, diagnostic_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='qwen3:0.6b')
    parser.add_argument('--model-extension', type=Path)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--context', type=int, default=2048)
    parser.add_argument('--max-tokens', type=int, default=128)
    parser.add_argument('--skip-pull', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--require-iron', action='store_true')
    parser.add_argument('--logprobs', action='store_true')
    parser.add_argument('--repeat-first', action='store_true')
    args = parser.parse_args(argv)
    minimum = 1 if diagnostic_only else 10
    if args.iterations < minimum or args.context < 512 or args.max_tokens < 1:
        parser.error(f'Use at least {minimum} iterations, context >=512 and max-tokens >=1')
    return args


def main(argv=None, *, diagnostic_only=False):
    args = parse_args(argv, diagnostic_only=diagnostic_only)
    if version('fastflow-sdk') != '0.1.0':
        raise RuntimeError('Use the pinned fastflow-sdk==0.1.0 environment')
    if not Path('/dev/accel/accel0').is_char_device():
        raise RuntimeError('Run in the host terminal with /dev/accel/accel0')
    out = args.output_dir or ROOT / 'artifacts/p0' / dt.datetime.now(dt.timezone.utc).strftime('baseline-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    print('Evidence:', out, flush=True)
    env = dict(os.environ, FLM_DISABLE_UPDATE_CHECK='1',
               # P4.4: a model root without the Q4NX text weights can be selected.
               FLM_MODEL_PATH=os.environ.get('P4_MODEL_ROOT') or str(ROOT / 'artifacts/models'),
               NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'),
               NPU_RUNTIME='hrx', OMP_NUM_THREADS='2')
    cli = [str(ROOT / '.venv/bin/flm')]
    library = None
    extension = None
    if args.model_extension:
        manifest = args.model_extension.resolve()
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        metadata = json.loads(manifest.read_text())
        library = (manifest.parent / metadata['library']).resolve()
        extension = {'manifest': str(manifest), 'library': str(library),
                     'library_sha256': hashlib.sha256(library.read_bytes()).hexdigest()}
        cli += ['--model-extension', str(manifest)]
    report = {'status': 'running', 'sdk_version': version('fastflow-sdk'),
              'model': args.model, 'backend': None, 'context': args.context,
              'max_tokens': args.max_tokens, 'seed': 42, 'temperature': 0,
              'iterations': args.iterations, 'warmups': 1,
              'diagnostic_only': diagnostic_only,
              'prompt': PROMPT, 'samples': [],
              'extension': extension, 'logprobs': args.logprobs,
              'environment_before': environment_info(),
              'model_inventory_scope': 'all Q4NX files under artifacts/models',
              'notes': ['TTFT is time to first content or reasoning delta.',
                        'Trial identifiers differ to prevent message-prefix reuse.',
                        'System swap counters include activity from other applications.',
                        'RSS/PSS include visible mappings; separate device/DMA totals are not inferred.']}
    if diagnostic_only:
        report['performance_comparison_valid'] = False
    sampler = MemorySampler(out / 'memory.jsonl')
    process = None
    server_log = None
    try:
        catalog = subprocess.run(cli + ['list', '--json'], capture_output=True,
                                 text=True, timeout=30, env=env, check=True)
        backend, record = select_backend(json.loads(catalog.stdout), args.model)
        report['backend'] = backend
        report['catalog_record'] = record
        print('Catalog backend:', backend, flush=True)
        probe = subprocess.run([str(ROOT / '.venv/bin/fastflow'), 'probe', '--json'],
                               capture_output=True, text=True, timeout=30, env=env, check=True)
        report['probe'] = json.loads(probe.stdout)
        if report['probe'].get('data', {}).get('usable_device_count', 0) < 1:
            raise RuntimeError('HRX probe found no usable NPU')
        if not args.skip_pull:
            print('Checking/downloading model; see pull.log', flush=True)
            with (out / 'pull.log').open('w') as log:
                pull = subprocess.Popen(cli + ['pull', args.model], env=env,
                                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    if pull.wait(timeout=1800):
                        raise RuntimeError('Model pull failed; see pull.log')
                finally:
                    if pull.poll() is None:
                        stop_process(pull)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        command = server_command(cli, args.model, backend, args.context, port)
        report['server_command'] = command
        sampler.start()
        server_log = (out / 'server.log').open('w')
        process = subprocess.Popen(command, env=env, stdout=server_log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        sampler.pid = process.pid
        url = f'http://127.0.0.1:{port}'
        deadline = time.monotonic() + 180
        while True:
            if process.poll() is not None:
                raise RuntimeError('Server exited during startup; see server.log')
            check_startup_log(out / 'server.log')
            try:
                with OPENER.open(url + '/v1/models', timeout=2) as response:
                    json.load(response)
                check_startup_log(out / 'server.log')
                break
            except (urllib.error.URLError, TimeoutError):
                if time.monotonic() > deadline:
                    raise RuntimeError('Server readiness timed out; see server.log')
                time.sleep(0.5)
        rounds = [('normal', trial) for trial in range(args.iterations + 1)]
        if args.repeat_first:
            rounds.append(('repeat', 1))
        for kind, trial in rounds:
            payload = {'model': args.model, 'stream': True,
                       'stream_options': {'include_usage': True},
                       'temperature': 0, 'seed': 42, 'max_tokens': args.max_tokens,
                       'think': False,
                       'messages': [{'role': 'system', 'content': f'Trial {trial:04d}. You are a Python coding assistant.'},
                                    {'role': 'user', 'content': PROMPT}]}
            if args.logprobs:
                payload.update(logprobs=True, top_logprobs=5)
            label = f'{trial:02d}' if kind == 'normal' else 'repeat-first'
            (out / f'request-{label}.json').write_text(json.dumps(payload, indent=2) + '\n')
            request = urllib.request.Request(url + '/v1/chat/completions',
                      data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            sample = request_sample(request, out / 'http-error-response.json')
            (out / f'response-{label}.json').write_text(json.dumps(sample, indent=2) + '\n')
            validate_sample(sample, args.context)
            if kind == 'repeat':
                report['repeat_first'] = sample
            elif trial == 0:
                report['warmup'] = sample
                if library:
                    report['extension']['mapped_by_server'] = mapped_library(process.pid, library)
                if args.require_iron:
                    report['iron_dispatch_evidence'] = iron_dispatch_evidence((out / 'server.log').read_text())
            else:
                report['samples'].append(sample)
            print(f'Trial {label}/{args.iterations}: TTFT={sample["client_ttft_s"]:.3f}s, '
                  f'decode={sample["usage"]["decoding_speed_tps"]:.2f} tok/s', flush=True)
            (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
            time.sleep(1)
        report['summary'] = summary(report['samples'])
        report['environment_after'] = environment_info()
        probe = subprocess.run([str(ROOT / '.venv/bin/fastflow'), 'probe', '--json'],
                               capture_output=True, text=True, timeout=30, env=env, check=True)
        report['probe_after'] = json.loads(probe.stdout)
        if args.require_iron:
            report['iron_dispatch_evidence'] = iron_dispatch_evidence((out / 'server.log').read_text())
        # Stop measurement before artifact hashing adds unrelated file-cache traffic.
        sampler.stop_event.set()
        sampler.join(timeout=5)
        stop_process(process)
        process = None
        server_log.close()
        server_log = None
        report['model_files'] = []
        for path in sorted((ROOT / 'artifacts/models').rglob('*.q4nx')):
            digest = hashlib.sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b''):
                    digest.update(chunk)
            report['model_files'].append({'path': str(path), 'bytes': path.stat().st_size,
                                           'sha256': digest.hexdigest()})
        report['status'] = 'pass'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        if process is not None:
            stop_process(process)
        if server_log is not None:
            server_log.close()
        if sampler.ident is not None:
            sampler.stop_event.set()
            sampler.join(timeout=5)
            report['memory'] = {'peak_server_tree_rss_kib': sampler.peak_rss_kib,
                                'peak_server_tree_pss_kib': sampler.peak_pss_kib,
                                'peak_server_tree_swap_kib': sampler.peak_swap_kib,
                                'peak_server_tree_pss_split_kib': sampler.peak_pss_split_kib,
                                'sampling_interval_s': 1,
                                'system_swap_page_deltas': {
                                    key: (sampler.last_swap or {}).get(key, 0) -
                                         (sampler.first_swap or {}).get(key, 0)
                                    for key in ['pswpin', 'pswpout']}}
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Result:', out / 'result.json', flush=True)
    return out


if __name__ == '__main__':
    main()
