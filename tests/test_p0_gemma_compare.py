"""Reject false integration evidence and isolate token/logprob disagreements."""

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import p0_baseline as baseline
import p0_gemma_compare as compare


def sample(token='x', score=-0.1):
    entry = {'token': token, 'bytes': list(token.encode()), 'logprob': score,
             'top_logprobs': [{'token': token, 'bytes': list(token.encode()), 'logprob': score}]}
    return {'events': [{'choices': [{'delta': {'content': token},
                                    'logprobs': {'content': [entry]}}]}]}


def report(library):
    value = {'status': 'pass', 'model': compare.MODEL, 'backend': 'flm',
             'context': 2048, 'seed': 42, 'temperature': 0,
             'max_tokens': 128, 'prompt': 'code', 'iterations': 10,
             'extension': {'library_sha256': library, 'mapped_by_server': [{'pid': 1}]},
             'model_files': [{'path': 'Gemma/model.q4nx', 'sha256': 'same-weights'}],
             'samples': [sample() for _ in range(10)], 'repeat_first': sample(),
             'summary': {'client_ttft_s': {'median': 1.0}}, 'memory': {}}
    if library == 'iron':
        value['iron_dispatch_evidence'] = {'IRON_DEQUANT_RETURN': [4], 'IRON_Q_PROJ_RETURN': [4]}
    return value


def write_pair(folder, stock=None, iron=None):
    paths = [Path(folder) / 'stock', Path(folder) / 'iron']
    for p, r in zip(paths, [stock or report('stock'), iron or report('iron')]):
        p.mkdir()
        (p / 'result.json').write_text(json.dumps(r))
        (p / 'server.log').write_text('stock' if p.name == 'stock' else 'IRON')
        for trial in range(11):
            (p / f'request-{trial:02d}.json').write_text(json.dumps({'trial': trial}))
        (p / 'request-repeat-first.json').write_text(json.dumps({'trial': 1}))
    return paths


class GemmaComparisonTests(unittest.TestCase):
    def test_expected_library_mapped_in_server(self):
        library = Path('/tmp/p0_expected_extension.so')
        maps = f'1000-2000 r-xp 00000000 00:00 123 {library}\n'
        with patch.object(baseline.Path, 'read_text', side_effect=[maps, '']):
            result = baseline.mapped_library(123, library)
        self.assertEqual(result, [{'pid': 123, 'path': str(library)}])

    def test_different_library_does_not_satisfy_mapping_check(self):
        maps = '1000-2000 r-xp 00000000 00:00 123 /tmp/other.so\n'
        with patch.object(baseline.Path, 'read_text', side_effect=[maps, '']):
            with self.assertRaisesRegex(RuntimeError, 'not mapped'):
                baseline.mapped_library(123, Path('/tmp/p0_expected_extension.so'))

    def test_memory_estimate_has_headroom(self):
        budget = compare.memory_budget(8 * 1024**2, 5.6)
        self.assertGreater(budget['required_kib'], 6 * 1024**2)
        with self.assertRaisesRegex(RuntimeError, 'Close unused applications'):
            compare.memory_budget(6 * 1024**2, 5.6)

    def test_init_log_alone_does_not_prove_dispatch(self):
        with self.assertRaisesRegex(RuntimeError, 'IRON_DEQUANT_RETURN'):
            baseline.iron_dispatch_evidence('IRON GEMM and dequant from /bundle/iron')

    def test_two_successful_completions(self):
        result = baseline.iron_dispatch_evidence('IRON GEMM and dequant from /bundle/iron\n'
                 '[P0] IRON_DEQUANT_RETURN state=4\n[P0] IRON_Q_PROJ_RETURN state=4\n')
        self.assertEqual(result['IRON_Q_PROJ_RETURN'], [4])

    def test_failed_completion_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'unsuccessful'):
            baseline.iron_dispatch_evidence('IRON GEMM and dequant from /bundle/iron\n'
                     'IRON_DEQUANT_RETURN state=9\nIRON_Q_PROJ_RETURN state=4')

    def test_matching_paired_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = write_pair(folder)
            result = compare.compare_runs(a, b)
        self.assertEqual(result['integration_evidence'], 'pass')
        self.assertEqual(result['numerical_assessment'], 'within_observed_stock_repeat')

    def test_identical_text_with_changed_logprob_requires_review(self):
        iron = report('iron')
        iron['samples'][0] = sample(score=-0.15)
        with tempfile.TemporaryDirectory() as folder:
            a, b = write_pair(folder, iron=iron)
            result = compare.compare_runs(a, b)
        self.assertEqual(result['numerical_assessment'], 'review_required')
        self.assertAlmostEqual(result['paired_samples'][0]['max_abs_selected_logprob_diff'], 0.05)

    def test_changed_weights_rejected(self):
        iron = report('iron')
        iron['model_files'][0]['sha256'] = 'changed'
        with tempfile.TemporaryDirectory() as folder:
            a, b = write_pair(folder, iron=iron)
            with self.assertRaisesRegex(RuntimeError, 'Weight files changed'):
                compare.compare_runs(a, b)

    def test_changed_request_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = write_pair(folder)
            (b / 'request-05.json').write_text('{"trial":5,"seed":17}')
            with self.assertRaisesRegex(RuntimeError, 'Request payloads differ'):
                compare.compare_runs(a, b)

    def test_same_library_rejected(self):
        iron = report('iron')
        iron['extension']['library_sha256'] = 'stock'
        with tempfile.TemporaryDirectory() as folder:
            a, b = write_pair(folder, iron=iron)
            with self.assertRaisesRegex(RuntimeError, 'same binary'):
                compare.compare_runs(a, b)

    def test_diverged_tokens_compare_only_the_common_prefix(self):
        a, b = sample(), sample()
        a['events'] += sample('a', -0.2)['events']
        b['events'] += sample('b', -3.0)['events']
        result = compare.compare_sample(a, b)
        self.assertEqual(result['common_token_prefix'], 1)
        self.assertFalse(result['tokens_equal'])
        self.assertEqual(result['max_abs_selected_logprob_diff'], 0)


if __name__ == '__main__':
    unittest.main()
