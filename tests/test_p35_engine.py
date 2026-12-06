"""Narrow source instrumentation, cached-CMake isolation and runlist evidence."""

import json
import contextlib
import io
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from iq2.engine_trace import instrument_engine
from scripts.p35_engine_run import completed_steps, numerical_comparison, capture_manifest, validate_reusable_baseline, NumericalMismatch
from scripts import p0_baseline
from scripts import p35_engine_run


class EngineBridgeTests(unittest.TestCase):
    def test_selected_build_root_records_device_failure_without_using_default_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'rms-engine'
            with patch.object(p35_engine_run.Path,'is_char_device',return_value=False), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'host terminal'):
                    p35_engine_run.main(['--build-root',str(root)])
            results = list(root.glob('run-*/result.json'))
            self.assertEqual(len(results),1)
            result = json.loads(results[0].read_text())
            self.assertEqual(result['status'],'failed')
            self.assertFalse(result['hardware_dispatch'])

    def test_cpp_dispatch_and_capture_match_real_SDK_enum(self):
        import fastflow_sdk_fastflowlm as flm
        source = (flm.gemma4e_root() / 'src/include/models/gemma4e/flm/aie2p/gemma4e_npu.hpp').read_text()
        actual_enum = re.search(r'constexpr int GEMMA4E_IS_GLOBAL_MASK.*?\} gemma4e_layer_type_t;', source, re.S).group()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cpp = path / 'check.cpp'
            cpp.write_text('#include "p35_layer_types.hpp"\n#include <cassert>\n' + actual_enum + '''
struct Sequences {
  static int swa(int c, int m) { return 10000 + c * 17 + m; }
  static int global(int c, int m) { return 20000 + c * 17 + m; }
  static int swa_skip(int c, int m) { return 30000 + c * 17 + m; }
  static int global_skip(int c, int m) { return 40000 + c * 17 + m; }
};
int main() {
  using namespace p35engine;
  assert(sequence_for_engine_type<Sequences>(e_gemma4e_swa_layer, 7, 4096) == 14215);
  assert(sequence_for_engine_type<Sequences>(e_gemma4e_global_layer, 7, 4096) == 24215);
  assert(sequence_for_engine_type<Sequences>(e_gemma4e_swa_layer_skip, 7, 4096) == 34215);
  assert(sequence_for_engine_type<Sequences>(e_gemma4e_global_layer_skip, 7, 4096) == 44215);
  assert(is_non_skip_swa(e_gemma4e_swa_layer));
  assert(!is_non_skip_swa(e_gemma4e_global_layer));
  assert(!is_non_skip_swa(e_gemma4e_swa_layer_skip));
  bool rejected = false;
  try { sequence_for_engine_type<Sequences>(4, 7, 4096); }
  catch (const std::runtime_error&) { rejected = true; }
  assert(rejected);
}
''')
            subprocess.run(['c++', '-std=c++17', '-I', str(ROOT / 'src/compat'), str(cpp), '-o', str(path / 'check')],
                           check=True, capture_output=True, text=True)
            subprocess.run([str(path / 'check')], check=True, capture_output=True, text=True)

    def test_reusable_baseline_requires_matching_completed_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            report = {'status': 'pass', 'model': 'gemma4-open-it:e2b', 'backend': 'flm', 'sdk_version': '0.1.0',
                      'iterations': 10, 'context': 2048, 'max_tokens': 32, 'seed': 42, 'temperature': 0,
                      'prompt': p0_baseline.PROMPT, 'samples': [{}] * 10, 'repeat_first': {'complete': True},
                      'extension': {'mapped_by_server': True, 'library_sha256': 'expected'}}
            (path / 'result.json').write_text(json.dumps(report))
            for i in range(11): (path / f'request-{i:02d}.json').write_text(json.dumps({'trial': i}))
            (path / 'request-repeat-first.json').write_text(json.dumps({'trial': 1}))
            self.assertEqual(validate_reusable_baseline(path, 'expected'), path)
            with self.assertRaises(ValueError): validate_reusable_baseline(path, 'changed')
            (path / 'result.json').write_text(json.dumps(dict(report, status='failed')))
            with self.assertRaises(ValueError): validate_reusable_baseline(path, 'expected')

    def test_capture_loader_accepts_engine_padding_and_rejects_truncation(self):
        import numpy as np
        from ml_dtypes import bfloat16
        from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE
        from iron.operators.flm.layer.design import LayerDims, LayerType
        from iron.operators.flm.layer.reference import rope_rms_layout
        dims = LayerDims(FLM_GEMMA4_E2B_DECODE, LayerType.SWA)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'metadata.json').write_text(json.dumps({'mode': 'passthrough', 'layer_type': 'swa',
                'layer_index': 0, 'context_len': 37, 'max_l': 4096, 'token_id': 1}))
            np.ones(8192, bfloat16).view(np.uint16).tofile(path / 'x.u16')
            np.zeros(2 * sum(w.size for w in dims.weights.values()), np.uint8).tofile(path / 'proj.bin')
            np.ones(6144, bfloat16).view(np.uint16).tofile(path / 'rms.u16')
            np.zeros(rope_rms_layout(dims)['size'], np.uint16).tofile(path / 'rope_rms.u16')
            np.zeros(262144, np.uint16).tofile(path / 'kv.u16')
            report = capture_manifest(path, 37)
            self.assertTrue(report['reference_query_finite'])
            self.assertEqual(report['x_semantic_elements'], 4608)
            # The standalone operator's logical shape is shorter than the
            # engine's actual padded buffer. Do not silently accept truncation.
            np.ones(4608, bfloat16).view(np.uint16).tofile(path / 'x.u16')
            with self.assertRaises(ValueError): capture_manifest(path, 37)

    def test_only_two_observation_lines_added_inside_forward(self):
        import fastflow_sdk_fastflowlm as flm
        source = (flm.gemma4e_root() / 'src/detail/gemma4e_npu/gemma4e_npu.cpp').read_text()
        changed = instrument_engine(source)
        inserted = [line for line in changed.splitlines(True) if 'FLM_OVERRIDE(p35_decode_' in line]
        self.assertEqual(len(inserted), 2)
        restored = changed
        for line in inserted: restored = restored.replace(line, '')
        self.assertEqual(restored, source)
        forward = changed.index('Impl::forward(int ids)')
        begin = changed.index('FLM_OVERRIDE(p35_decode_begin', forward)
        end = changed.index('FLM_OVERRIDE(p35_decode_complete', begin)
        self.assertLess(begin, changed.index('this->layers_run.execute()', forward))
        self.assertLess(changed.index('"Gemma4 layer runlist"', forward), end)
        self.assertLess(end, changed.index('this->lm_head_run.start()', forward))
        with self.assertRaises(ValueError): instrument_engine(source + '// changed\n')

    def test_CMake_source_hook_does_not_leak_to_other_cached_builds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp); original = path / 'src/detail/gemma4e_npu/gemma4e_npu.cpp'
            original.parent.mkdir(parents=True); original.write_text('int source() { return 1; }\n')
            replacement = path / 'trace.cpp'; replacement.write_text('int source() { return 2; }\n')
            (path / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.24)
project(gemma4e_open_extension LANGUAGES CXX)
add_library(gemma4e_open_extension STATIC "${CMAKE_CURRENT_SOURCE_DIR}/src/detail/gemma4e_npu/gemma4e_npu.cpp")
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/sources.txt" CONTENT "$<TARGET_PROPERTY:gemma4e_open_extension,SOURCES>")
''')
            # Same cache, first candidate then an unrelated engine header.
            for header in ('p35_engine_overrides.hpp', 'p35_engine_shadow_overrides.hpp',
                           'p35_engine_rms_shadow_overrides.hpp', 'other_override.hpp'):
                result = subprocess.run(['cmake', '-S', str(path), '-B', str(path / 'build'),
                    '-DCMAKE_PROJECT_INCLUDE=' + str(ROOT / 'src/compat/p35_engine_source.cmake'),
                    '-DFLM_EXTENSION_ENGINE_HEADER=' + header, '-DP35_TRACE_CPP=' + str(replacement)],
                    capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                sources = (path / 'build/sources.txt').read_text()
                self.assertEqual(str(replacement) in sources, header in ('p35_engine_overrides.hpp', 'p35_engine_shadow_overrides.hpp',
                                                                         'p35_engine_rms_shadow_overrides.hpp'))
                if header == 'other_override.hpp': self.assertIn('gemma4e_npu.cpp', sources)

    def test_runlist_evidence_requires_real_completed_sequential_steps(self):
        init = 'INIT mode=passthrough layer_backend=mixed_array weights=Q4NX prefill=P0\n'
        capture = 'CAPTURE stage=decode_after_embedding_before_layers context=83\n'
        calls = ''.join(f'DECODE_DONE mode=passthrough path=runlist context={82+i} count={i} state=4\n' for i in range(1, 5))
        self.assertEqual(completed_steps(init + capture + calls, 4, 5)['completed_decode_steps'], 4)
        for bad in (capture + calls, init + calls, init + capture + calls.replace('state=4', 'state=5', 1),
                    init + capture + calls.replace('count=2', 'count=1'),
                    init + capture + calls.replace('path=runlist', 'path=immediate', 1)):
            with self.assertRaises(ValueError): completed_steps(bad, 4, 5)

    def test_comparison_keeps_observed_repeat_as_numerical_budget(self):
        def sample(prob):
            return {'events': [{'choices': [{'delta': {'content': 'code'}, 'logprobs': {'content': [
                {'token': 'code', 'bytes': [99, 111, 100, 101], 'logprob': prob,
                 'top_logprobs': [{'token': 'code', 'bytes': [99, 111, 100, 101], 'logprob': prob}]}]}}]}]}
        original = dict(status='pass', extension={'mapped_by_server': True, 'library_sha256': 'original'},
                        model='gemma', backend='flm', context=2048, seed=42, temperature=0, max_tokens=32,
                        prompt='code', iterations=10, model_files=[{'path': 'weights', 'sha256': 'fixed'}],
                        samples=[sample(-1)] * 10, repeat_first=sample(-1))
        candidate = dict(original, extension={'mapped_by_server': True, 'library_sha256': 'candidate'})
        self.assertEqual(numerical_comparison(original, candidate)['assessment'], 'within_observed_baseline_repeat')
        with self.assertRaises(NumericalMismatch) as caught:
            numerical_comparison(original, dict(candidate, samples=[sample(-1.001)] * 10))
        details = caught.exception.comparison
        self.assertEqual(details['assessment'], 'rejected')
        self.assertEqual(details['rejected_pair_indices'], list(range(10)))
        self.assertEqual(details['calibration']['max_abs_selected_logprob_diff'], 0)
        self.assertEqual(len(details['paired_samples']), 10)
        different_top5 = sample(-1)
        different_top5['events'][0]['choices'][0]['logprobs']['content'][0]['top_logprobs'][0]['token'] = 'other'
        with self.assertRaises(NumericalMismatch) as caught:
            numerical_comparison(original, dict(candidate, samples=[different_top5] * 10))
        self.assertFalse(caught.exception.comparison['paired_samples'][0]['top5_candidate_sets_equal'])
        with self.assertRaises(ValueError): numerical_comparison(original, dict(candidate, context=4096))

    def test_diagnostic_compares_raw_BF16_bits_including_NaN_and_signed_zero(self):
        import numpy as np
        from ml_dtypes import bfloat16
        from scripts.p35_diagnose import bit_comparison
        a = {'x': np.array([0, 0x8000, 0x7fc1, 0x3f80], np.uint16).view(bfloat16),
             'kv': np.zeros(8, bfloat16)}
        b = {key: value.copy() for key,value in a.items()}
        self.assertTrue(bit_comparison(a,b)['x']['bits_equal'])
        b['x'].view(np.uint16)[1] = 0
        b['x'].view(np.uint16)[2] = 0x7fc2
        result = bit_comparison(a,b)
        self.assertEqual(result['x']['first_indices'], [1,2])
        self.assertEqual(result['x']['mismatched_elements'], 2)
        self.assertTrue(result['kv']['bits_equal'])
        with self.assertRaises(ValueError): bit_comparison(a, dict(b,kv=b['kv'][:-1]))
