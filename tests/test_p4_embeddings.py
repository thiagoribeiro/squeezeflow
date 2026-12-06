"""Numerical and allocation contracts for the engine's compact embedding lookup."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from iq2.compact_embedding import CompactEmbeddingProbe
from iq2.q5_oracle import Q5Oracle
from iq2.reference import bf16_bits
from scripts import p4_embedding_run
from test_p4_model import mixed_model


class CompactEmbeddingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();path=Path(cls.temp.name)
        cls.probe=CompactEmbeddingProbe(path/'probe');cls.oracle=Q5Oracle(path/'oracle')

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_Q5_decoder_and_scaled_BF16_match_unchanged_GGML_with_engine_flags(self):
        rng=np.random.default_rng(92)
        raw=rng.integers(0,256,(1024,176),dtype=np.uint8)
        half=raw[:,:4].copy().view('<u2')
        half[(half&0x7c00)==0x7c00]=0x7bff
        raw[:,:4]=half.view(np.uint8).reshape(-1,4)
        expected=self.oracle(raw.tobytes())
        np.testing.assert_array_equal(self.probe(raw.tobytes()).view(np.uint32),expected.view(np.uint32))
        for scale in [1.0,16.0,float(np.sqrt(np.float32(1536)))]:
            np.testing.assert_array_equal(self.probe(raw.tobytes(),scale),bf16_bits(expected*np.float32(scale)))

    def test_malformed_and_nonfinite_embedding_rows_are_rejected(self):
        for raw in [b'',bytes(175),bytes(177)]:
            with self.assertRaises(ValueError):self.probe(raw,1)
        raw=bytearray(176);raw[:2]=b'\x00\x7c';raw[4]=1
        with self.assertRaises(ValueError):self.probe(bytes(raw),1)

    def test_owned_engine_changes_both_embedding_types_and_allocations_only(self):
        import fastflow_sdk_fastflowlm as flm
        spec=importlib.util.spec_from_file_location('build_p4_embeddings',ROOT/'scripts/build-p4-embeddings.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        original=flm.gemma4e_root()/'src/detail/gemma4e_npu'
        with tempfile.TemporaryDirectory() as tmp:
            copied=Path(tmp)/'source';module.copy_engine(original,copied)
            cpp=(copied/'gemma4e_npu.cpp').read_text();header=(copied/'gemma4e_npu_detail.hpp').read_text()
            self.assertEqual(cpp.count('std::make_unique<p4compact::Embedding>'),2)
            self.assertNotIn('std::make_unique<embedding_q8_0>',cpp)
            self.assertEqual(header.count('std::unique_ptr<p4compact::Embedding>'),2)
            self.assertEqual(cpp.replace('std::make_unique<p4compact::Embedding>','std::make_unique<embedding_q8_0>'),
                             (original/'gemma4e_npu.cpp').read_text())
            for file in original.iterdir():
                if file.name not in ['gemma4e_npu.cpp','gemma4e_npu_detail.hpp']:
                    self.assertEqual((copied/file.name).read_bytes(),file.read_bytes())

    def test_prefill_and_decode_captures_require_exact_scaled_GGML_bits(self):
        data,expected=mixed_model()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);checkpoint=root/'model.gguf';checkpoint.write_bytes(data)
            for name,scale in p4_embedding_run.BINDINGS.items():
                raw=expected[name][len(expected[name])//2:]
                bits=bf16_bits(self.oracle(raw)*scale)
                for phase in ['prefill','decode']:
                    prefix=str(root/(name+'-'+phase))
                    Path(prefix+'.json').write_text(json.dumps({'tensor':name,'phase':phase,'dtype':'BF16_RNE','token':1,'scale':float(scale)}))
                    bits.tofile(prefix+'.u16')
            result=p4_embedding_run.check_captures(root,checkpoint)
            self.assertEqual(len(result),4)
            damaged=root/'token_embd.weight-decode.u16'
            bits=np.fromfile(damaged,np.uint16);bits[0]^=1;bits.tofile(damaged)
            with self.assertRaises(AssertionError):p4_embedding_run.check_captures(root,checkpoint)

    def test_build_includes_the_generated_completion_traces_and_rejects_untraced_binary(self):
        spec=importlib.util.spec_from_file_location('build_p4_trace',ROOT/'scripts/build-p4-embeddings.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            header=module.prepare_dispatch_header(Path(tmp))
            wrapper=(ROOT/'src/compat/p4_embedding_overrides.hpp').read_text()
            self.assertIn('#include "'+header.name+'"',wrapper)
            text=header.read_text()
            for marker in ['IRON_DEQUANT_RETURN state=','IRON_Q_PROJ_RETURN state=']:
                self.assertIn(marker,text)
            untraced=ROOT/'artifacts/p4/engine-embeddings/untraced-build/libgemma4e_open_extension.so'
            if untraced.exists():
                with self.assertRaisesRegex(ValueError,'lacks required dispatch marker'):
                    module.validate_dispatch_markers(untraced)

    def test_baseline_reuse_rejects_incomplete_measurements_or_changed_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);weights=root/'model.q4nx';weights.write_bytes(b'checkpoint')
            library=ROOT/'artifacts/p0/gemma4-gemm-dequant/engine/bundle/lib/libgemma4e_open_extension.so'
            result={'status':'pass','sdk_version':'0.1.0','model':p4_embedding_run.MODEL,'backend':'flm',
                    'context':2048,'max_tokens':32,'seed':42,'temperature':0,'iterations':10,
                    'prompt':p4_embedding_run.baseline.PROMPT,'logprobs':True,'samples':[{}]*10,
                    'extension':{'mapped_by_server':[{'pid':1}],'library_sha256':'expected-library'},
                    'model_files':[{'path':str(weights),'sha256':p4_embedding_run.file_sha(weights)}]}
            real_sha=p4_embedding_run.file_sha
            with patch.object(p4_embedding_run,'file_sha',side_effect=lambda p:'expected-library' if Path(p)==library else real_sha(p)):
                manifest=root/'result.json';manifest.write_text(json.dumps(result))
                self.assertEqual(p4_embedding_run.reusable_baseline(root),root.resolve())
                result['samples'].pop();manifest.write_text(json.dumps(result))
                with self.assertRaises(ValueError):p4_embedding_run.reusable_baseline(root)
                result['samples'].append({});manifest.write_text(json.dumps(result));weights.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'checkpoint changed'):p4_embedding_run.reusable_baseline(root)
