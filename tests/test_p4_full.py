"""Mixed GGUF decoder, bounded full-engine source route and native evidence gates."""
import os
import ctypes
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx',NPU_CACHE_HOME=str(ROOT/'artifacts/npu-cache'),OPENBLAS_NUM_THREADS='2')
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from iq2.gguf_reference import GGUFOracle,HostGGUFDecode,records,BYTES
from iq2.fixtures import random_blocks
from iq2.compact_gguf import MappedGGUF
from iq2.full_engine import copy_full_engine,replace_body
from scripts.p4_full_run import check_log


class FullGGUFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();path=Path(cls.temp.name)
        cls.oracle=GGUFOracle(path/'oracle');cls.decode=HostGGUFDecode(path/'decode')
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_four_formats_match_original_GGML_for_random_finite_scale_blocks(self):
        rng=np.random.default_rng(205)
        for kind,size in BYTES.items():
            if kind==16:raw=random_blocks(512)
            else:
                data=rng.integers(0,256,(512,size),dtype=np.uint8)
                offset=80 if kind==10 else 0
                halves=data[:,offset:offset+4].copy().view('<u2')
                halves[(halves&0x7c00)==0x7c00]=0x7bff
                data[:,offset:offset+4]=halves.view(np.uint8).reshape(-1,4);raw=data.tobytes()
            np.testing.assert_array_equal(self.decode(records(kind,raw)),self.oracle(kind,raw))

    def test_actual_tensor_samples_cover_every_quantized_matrix(self):
        checkpoint=ROOT/'artifacts/p4/complete-model/Gemma-4-E2B-it-IQ2_XXS.gguf'
        count=0
        with MappedGGUF(checkpoint) as model:
            for tensor in model.index['tensors']:
                kind=tensor['ggml_type']
                if kind not in BYTES:continue
                with model.tensor(tensor['name']) as view:raw=bytes(view[:4*BYTES[kind]])
                np.testing.assert_array_equal(self.decode(records(kind,raw)),self.oracle(kind,raw));count+=1
        self.assertEqual(count,317)

    def test_unknown_records_fail_visibly_and_invalid_lengths_are_rejected(self):
        unknown=np.zeros(720,np.uint8);unknown.reshape(4,180)[:,0]=99
        self.assertTrue(np.all(self.decode(unknown)==0x7fc0))
        with self.assertRaises(ValueError):self.decode(np.zeros(719,np.uint8))
        with self.assertRaises(ValueError):records(13,bytes(175))

    def test_production_BF16_packing_matches_the_existing_SDK_checkpoint_bytes(self):
        # Compile the production scatter, then compare with the SDK's stored
        # projection layout, independently of our matrix fixture generator.
        text=(ROOT/'src/compat/p4_full_overrides.hpp').read_text()
        match=re.search(r'  auto place=\[&\]\(size_t block,const uint16_t\* values\)\{(.*?)\n  \};',text,re.S)
        self.assertIsNotNone(match)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cpp=root/'pack.cpp';library=root/'pack.so'
            cpp.write_text('#include <cstdint>\n#include <cstddef>\n#include <cstring>\n'
                'extern "C" void pack(const uint16_t* src,uint16_t* destination,size_t k,size_t n){\n'
                'auto place=[&](size_t block,const uint16_t* values){'+match[1]+'\n};\n'
                'for(size_t b=0;b<n*k/256;++b)place(b,src+b*256);}\n')
            subprocess.run(['c++','-std=c++20','-O2','-shared','-fPIC',str(cpp),'-o',str(library)],check=True,capture_output=True)
            lib=ctypes.CDLL(str(library));lib.pack.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t]
            with MappedGGUF(ROOT/'artifacts/p4/complete-model/Gemma-4-E2B-it-IQ2_XXS.gguf') as model:
                with model.tensor('per_layer_model_proj.weight') as view:raw=bytes(view)
            source=np.frombuffer(raw,np.uint16);actual=np.empty_like(source)
            lib.pack(source.ctypes.data,actual.ctypes.data,1536,8960)
            with (ROOT/'artifacts/models/models/Gemma4-Open-E2B-IT-NPU2/model.q4nx').open('rb') as file:
                size=struct.unpack('<Q',file.read(8))[0];index=json.loads(file.read(size))
                tensor=index['model.per_layer_model_proj.weight_prefill'];start,end=tensor['data_offsets']
                self.assertEqual(tensor['shape'],[140,6,16384])
                file.seek(8+size+start);expected=np.frombuffer(file.read(end-start),np.uint16)
            np.testing.assert_array_equal(actual,expected)

    def test_owned_engine_loads_GGUF_and_removes_persistent_projection_allocations(self):
        import fastflow_sdk_fastflowlm as flm
        with tempfile.TemporaryDirectory() as tmp:
            destination=Path(tmp)/'engine';copy_full_engine(flm.gemma4e_root()/'src/detail/gemma4e_npu',destination)
            cpp=(destination/'gemma4e_npu.cpp').read_text();prefill=(destination/'gemma4e_prefill.hpp').read_text()
            start=cpp.index('void gemma4e_npu::Impl::load_weights(Q4NX& q4nx)')
            end=cpp.index('int gemma4e_npu::Impl::checkpoint()',start)
            self.assertNotIn('q4nx.load_weights',cpp[start:end])
            self.assertNotIn('desc.load_layer_weights',cpp[start:end])
            self.assertIn('p4full::load_vectors',cpp[start:end])
            self.assertNotIn('create_bo_buffer<u8>(proj_buffer_size)',cpp)
            self.assertNotIn('create_bo_buffer<bf16>(PLI_D * D * 2)',cpp)
            self.assertNotIn('create_bo_buffer<u8>(desc.get_lm_head_w_size())',cpp)
            start=cpp.index('buffer<bf16> gemma4e_npu::Impl::forward(int ids)')
            end=cpp.index('buffer<bf16> gemma4e_npu::Impl::prefill(',start)
            self.assertIn('return prefill(next,nullptr)',cpp[start:end])
            self.assertNotIn('layers_run.execute',cpp[start:end])
            for name in ['qkv_weights','o_weights','gate_weights','up_weights','down_weights']:
                self.assertRegex(prefill,r'this->'+name+r'\s*= dequant_app_manager->create_bo_buffer<bf16>\(1\)')
        with self.assertRaises(ValueError):replace_body('nothing','missing','body')

    def test_native_acceptance_requires_all_layers_per_logit_and_both_selftests(self):
        log='DECODER_SELFTEST_PASS formats=IQ2_XXS,Q2_K,Q4_K,Q5_K blocks=4096 state=4\n'
        log+='MATRIX_SELFTEST_PASS formats=IQ2_XXS,Q2_K,Q4_K,Q5_K,BF16 state=4\n'
        log+='WEIGHTS_LOADED source=GGUF layers=35 persistent_Q4NX_projection_bytes=0\n'
        log+=''.join(f'MATRIX_BASIS_CASE_PASS tensor=matrix-{i} state=4\n' for i in range(11))
        log+='DECODE_WITH_PREFILL context=20\n'
        for step in range(2):
            log+=''.join(f'LAYER_BEGIN layer={i} context={step}\n' for i in range(35))
            log+=f'TOKEN_LOGITS_DONE projections={300+step*300} dequant_batches={1000+step*1000} state=4\n'
        self.assertEqual(check_log(log,2)['completed_full_layer_traversals'],2)
        for broken in [log.replace('LAYER_BEGIN layer=17 context=0','LAYER_BEGIN layer=18 context=0'),
                       log.replace('MATRIX_SELFTEST_PASS','MATRIX_SELFTEST_FAILED'),log.replace('DECODE_WITH_PREFILL','no-decode'),
                       log.replace('MATRIX_BASIS_CASE_PASS tensor=matrix-5 state=4','missing-case')]:
            with self.assertRaises(ValueError):check_log(broken,2)
