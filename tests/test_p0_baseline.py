"""Guard against reporting incomplete, cached or wrong-context API runs as baselines."""

import importlib.util
import contextlib
import io
import json
from pathlib import Path
import time
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

source = Path(__file__).resolve().parents[1] / 'scripts/p0_baseline.py'
spec = importlib.util.spec_from_file_location('p0_baseline', source)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


def usage():
    return {'max_kv_token_capacity': 2048,
            'prompt_tokens_details': {'cached_tokens': 0},
            'prompt_tokens': 128, 'completion_tokens': 32,
            'prefill_duration_ttft': 0.25, 'decoding_duration': 1.0,
            'prefill_speed_tps': 512.0, 'decoding_speed_tps': 32.0}


def stream(events, done=True):
    data = ''.join('data: ' + json.dumps(e) + '\n\n' for e in events)
    if done:
        data += 'data: [DONE]\n\n'
    return io.BytesIO(data.encode())


class BaselineProtocolTests(unittest.TestCase):
    def test_short_diagnostic_keeps_normal_benchmark_minimum_and_input_guards(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit): baseline.parse_args(['--iterations','1'])
            self.assertEqual(baseline.parse_args(['--iterations','10']).iterations,10)
            self.assertEqual(baseline.parse_args(['--iterations','1'],diagnostic_only=True).iterations,1)
            for argv in (['--iterations','0'],['--context','511'],['--max-tokens','0']):
                with self.assertRaises(SystemExit): baseline.parse_args(argv,diagnostic_only=True)

    def test_qwen_catalog_backend_reaches_server_command(self):
        catalog = {'models': [{'model': 'qwen3:0.6b', 'name': 'qwen3:0.6b',
                              'backend': 'flm', 'backend_provider': 'builtin',
                              'files': ['config.json', 'model.q4nx']}]}
        backend, record = baseline.select_backend(catalog, 'qwen3:0.6b')
        command = baseline.server_command(['flm'], 'qwen3:0.6b', backend, 2048, 12345)
        self.assertEqual(command[command.index('--backend') + 1], 'flm')
        self.assertNotIn('flm_npu', command)
        self.assertEqual(record['backend_provider'], 'builtin')

    def test_gpu_catalog_backend_rejected(self):
        catalog = {'models': [{'model': 'example', 'backend': 'hip', 'files': ['model.q4nx']}]}
        with self.assertRaisesRegex(RuntimeError, 'P0 requires catalog backend'):
            baseline.select_backend(catalog, 'example')

    def test_missing_catalog_model_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'absent'):
            baseline.select_backend({'models': []}, 'missing')

    def test_model_load_failure_detected_even_when_server_starts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'server.log'
            path.write_text("[ERROR] Failed to load model: Backend 'flm_npu' is not available; it provides: flm\n"
                            '[FLM] Starting server on port 51575...\n')
            with self.assertRaisesRegex(RuntimeError, 'provides: flm'):
                baseline.check_startup_log(path)

    def test_http_error_body_preserved(self):
        body = b'{"error":{"message":"backend is not available"}}'
        error = urllib.error.HTTPError('http://127.0.0.1/v1/chat/completions', 500,
                                       'Internal Server Error', {}, io.BytesIO(body))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'http-error.json'
            with patch.object(baseline.OPENER, 'open', side_effect=error):
                with self.assertRaisesRegex(RuntimeError, 'backend is not available'):
                    baseline.request_sample(object(), path)
            saved = json.loads(path.read_text())
            self.assertEqual(saved['http_status'], 500)
            self.assertEqual(json.loads(saved['response_body'])['error']['message'], 'backend is not available')

    def test_separate_final_usage_event(self):
        events = [{'choices': [{'delta': {'role': 'assistant'}}], 'usage': None},
                  {'choices': [{'delta': {'content': 'def merge_intervals'}}], 'usage': None},
                  {'choices': [], 'usage': usage()}]
        result = baseline.consume_stream(stream(events), time.perf_counter())
        baseline.validate_sample(result, 2048)
        self.assertEqual(result['usage']['completion_tokens'], 32)
        self.assertEqual(len(result['events']), 3)
        self.assertGreaterEqual(result['client_ttft_s'], 0)

    def test_reasoning_token_counts_for_ttft(self):
        events = [{'choices': [{'delta': {'reasoning_content': 'Consider'}}]},
                  {'choices': [], 'usage': usage()}]
        result = baseline.consume_stream(stream(events), time.perf_counter())
        self.assertIsNotNone(result['client_ttft_s'])

    def test_truncated_stream_rejected(self):
        events = [{'choices': [{'delta': {'content': 'partial'}}]},
                  {'choices': [], 'usage': usage()}]
        with self.assertRaisesRegex(RuntimeError, 'Incomplete stream'):
            baseline.consume_stream(stream(events, done=False), time.perf_counter())

    def test_stream_error_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'prefill failed'):
            baseline.consume_stream(stream([{'error': {'message': 'prefill failed'}}]), time.perf_counter())

    def test_cached_prefill_rejected(self):
        u = usage()
        u['prompt_tokens_details']['cached_tokens'] = 64
        with self.assertRaisesRegex(RuntimeError, 'Cached prompt'):
            baseline.validate_sample({'usage': u}, 2048)

    def test_hidden_eight_k_context_rejected(self):
        u = usage()
        u['max_kv_token_capacity'] = 8192
        with self.assertRaisesRegex(RuntimeError, 'KV capacity'):
            baseline.validate_sample({'usage': u}, 2048)

    def test_missing_metric_rejected(self):
        u = usage()
        del u['decoding_speed_tps']
        with self.assertRaisesRegex(RuntimeError, 'decoding_speed_tps'):
            baseline.validate_sample({'usage': u}, 2048)

    def test_median_and_p95(self):
        samples = [{'client_ttft_s': n, 'usage': usage()} for n in range(1, 11)]
        result = baseline.summary(samples)
        self.assertEqual(result['client_ttft_s']['median'], 5.5)
        self.assertAlmostEqual(result['client_ttft_s']['p95'], 9.55)


if __name__ == '__main__':
    unittest.main()
