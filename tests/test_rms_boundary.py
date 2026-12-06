"""Experimental RMS ABI and explicit handling of physical engine padding."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
import numpy as np
from ml_dtypes import bfloat16

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from iq2.rms_boundary import directory,norm_header,residual_kernel,HEADER_SHA256
from aie.iron.kernels import flm_gemma4
from aie.utils import set_current_device
from aie.iron.device import NPU2
from scripts.p35_rms_boundary import padded_arrays


class RMSBoundaryTests(unittest.TestCase):
    def test_engine_candidate_requires_native_validation_of_unchanged_RMS_source(self):
        spec=importlib.util.spec_from_file_location('build_rms_engine',ROOT/'scripts/build-p35-engine.py')
        builder=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/'kernel.py';source.write_text('validated source\n')
            proof={'status':'RMS_expression_layer_capture_pass','hardware_dispatch':True,
                   'input_norm_bits_equal_CPU':True,'full_layer_x_and_KV_bits_equal_CPU_and_vendor':True,
                   'repeats':2,'source_sha256':{'kernel.py':hashlib.sha256(source.read_bytes()).hexdigest()}}
            path=root/'decision.json';path.write_text(json.dumps(proof))
            self.assertEqual(builder.validate_rms_evidence(path,root),proof)
            source.write_text('changed after validation\n')
            with self.assertRaisesRegex(ValueError,'source changed'):builder.validate_rms_evidence(path,root)
            proof['hardware_dispatch']=False;path.write_text(json.dumps(proof))
            with self.assertRaisesRegex(ValueError,'native capture validation'):builder.validate_rms_evidence(path,root)

    def test_experimental_kernel_preserves_all_residual_ABIs_and_installed_header(self):
        path=directory()/'rms_norm.h'
        before=path.read_bytes()
        with set_current_device(NPU2()):
            original=flm_gemma4.flm_gemma4_decode_rms_residual()
            experimental=residual_kernel('expression')
        self.assertEqual(original.arg_types(),experimental.arg_types())
        for name in ('rms_middle','rms_finish'):
            self.assertEqual(getattr(original,name).arg_types(),getattr(experimental,name).arg_types())
        self.assertEqual(norm_header('sdk').encode(),before)
        self.assertEqual(path.read_bytes(),before)
        self.assertEqual(hashlib.sha256(before).hexdigest(),HEADER_SHA256)
        with self.assertRaises(ValueError):norm_header('other')

    def test_padding_preserves_raw_bits_and_rejects_semantic_truncation(self):
        op=SimpleNamespace(buffers=[SimpleNamespace(name='x',host_shape=(4,),host_dtype=bfloat16),
                                   SimpleNamespace(name='kv',host_shape=(8,),host_dtype=bfloat16)])
        x=np.array([0x3f80,0x7fc1,0x8000,0x4000,0,0],np.uint16).view(bfloat16)
        sources={'x':x,'kv':np.array([0x7fc2,0x3f80],np.uint16).view(bfloat16)}
        arrays=padded_arrays(op,sources)
        np.testing.assert_array_equal(arrays['x'].view(np.uint16),x[:4].view(np.uint16))
        np.testing.assert_array_equal(arrays['kv'].view(np.uint16),[0x7fc2,0x3f80,0,0,0,0,0,0])
        x.view(np.uint16)[4]=1
        with self.assertRaises(ValueError):padded_arrays(op,sources)
        sources['x']=x[:4]
        sources['kv']=np.ones(9,bfloat16)
        with self.assertRaises(ValueError):padded_arrays(op,sources)
