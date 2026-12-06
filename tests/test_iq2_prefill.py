"""Weight provenance, named GGUF extraction and the actual C++ package ABI."""

import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
import hashlib
import numpy as np
from iq2.gguf_fixture import extract
from iq2.prefill_package import (K, N, URL, COMMIT, GGUF_TENSOR, METADATA, HEADER,
                                 package_bytes, inspect_package, fnv64)
from iq2.fused import pack_iq2_tiles
from iq2.prefill_control import engine_control_gemm, control_contract, validate_control_contract
from iq2.projection import reorder_bfp, projection_gemm
from aie.utils import bfp, set_current_device
from aie.iron.device import NPU2
from ml_dtypes import bfloat16
from scripts.p3_prefill_run import completion_evidence


def text(s):
    b = s.encode()
    return struct.pack('<Q', len(b)) + b


def named_gguf(kind=16, architecture='gemma4'):
    metadata = dict(METADATA, **{'general.architecture': architecture})
    data = b'GGUF' + struct.pack('<IQQ', 3, 2, len(metadata))
    for name, value in metadata.items():
        data += text(name) + (struct.pack('<I', 8) + text(value) if isinstance(value, str)
                             else struct.pack('<II', 4, value))
    data += text('other.weight') + struct.pack('<IQQIQ', 2, 256, 4, 16, 0)
    data += text(GGUF_TENSOR) + struct.pack('<IQQIQ', 2, 256, 8, kind, 288)
    data += bytes((-len(data)) % 32)
    target = bytes(range(66)) * 8
    return data + bytes(288) + target, target


class PrefillContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Synthetic all-zero scales; never staged as a real integration fixture.
        cls.raw = bytes(N * (K // 256) * 66)
        cls.reference = np.zeros(K * N * 9 // 8, np.uint8)
        cls.provenance = {'tensor': GGUF_TENSOR, 'shape': [K, N], 'ggml_type': 16,
                          'validated_metadata': METADATA, 'source': URL, 'commit': COMMIT,
                          'sha256': hashlib.sha256(cls.raw).hexdigest()}
        cls.data = package_bytes(cls.raw, cls.reference, cls.provenance)

    def test_engine_control_packing_uses_128_value_slices(self):
        # Asymmetric nonzero weights expose the 16-vs-128 slice permutation.
        weights = np.random.default_rng(42).standard_normal((N, K)).astype(bfloat16)
        linear = bfp.encode(weights.astype(np.float32), rounding='floor').reshape(-1)
        with set_current_device(NPU2()):
            packed = engine_control_gemm().pack_b(weights.T)
            isolated = projection_gemm(256, K, N).pack_b(weights.T)
            contract = control_contract()
        self.assertEqual(contract['ct_k'], 128)
        np.testing.assert_array_equal(packed, reorder_bfp(linear, K, N, ct_k=128))
        np.testing.assert_array_equal(isolated, reorder_bfp(linear, K, N, ct_k=16))
        self.assertFalse(np.array_equal(packed, isolated))

    def test_stale_reference_packing_rejected(self):
        with set_current_device(NPU2()):
            contract = control_contract()
            validate_control_contract({'reference_control': contract})
            for manifest in ({}, {'reference_control': dict(contract, ct_k=16)},
                             {'reference_control': dict(contract, factory_sha256='stale')}):
                with self.assertRaisesRegex(ValueError, 'Reference BFP layout/factory is stale'):
                    validate_control_contract(manifest)

    def test_named_whole_matrix_extraction_and_model_metadata(self):
        data, target = named_gguf()
        actual, metadata = extract(io.BytesIO(data), tensor_name=GGUF_TENSOR,
                                   whole_tensor=True, required_metadata=METADATA)
        self.assertEqual(actual, target)
        self.assertEqual(metadata['tensor'], GGUF_TENSOR)
        self.assertEqual(metadata['blocks'], 8)
        self.assertEqual(metadata['validated_metadata'], METADATA)
        for kind, architecture in ((17, 'gemma4'), (16, 'llama')):
            data, _ = named_gguf(kind, architecture)
            with self.assertRaises(ValueError):
                extract(io.BytesIO(data), tensor_name=GGUF_TENSOR, whole_tensor=True, required_metadata=METADATA)
        with self.assertRaises(ValueError):
            extract(io.BytesIO(named_gguf()[0]), tensor_name='absent.weight', whole_tensor=True)

    def test_package_roundtrip_and_layout_recover_original_records(self):
        metadata = inspect_package(self.data)
        self.assertEqual(HEADER.size, 136)
        self.assertEqual(metadata['payload_bytes'], 811008)
        self.assertEqual(metadata['reference_BFP_fnv64'], fnv64(self.reference))
        recovered = pack_iq2_tiles(np.frombuffer(self.data[HEADER.size:], np.uint8), K, N, inverse=True)
        self.assertEqual(recovered.tobytes(), self.raw)

    def test_wrong_provenance_target_or_corrupted_payload_rejected(self):
        for patch in ({'tensor': 'blk.1.attn_q.weight'}, {'source': URL.replace('Gemma', 'Qwen')},
                      {'commit': 'main'}, {'shape': [N, K]}, {'validated_metadata': {}}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                package_bytes(self.raw, self.reference, dict(self.provenance, **patch))
        for offset in (16, len(self.data) - 1):
            data = bytearray(self.data)
            data[offset] ^= 1
            with self.assertRaises(ValueError):
                inspect_package(data)
        with self.assertRaises(ValueError):
            inspect_package(self.data[:-1])

    def test_Cpp_loader_agrees_with_Python_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            source = path / 'check.cc'
            source.write_text('''#include "p3_iq2_package.hpp"
#include <iostream>
int main(int argc, char **argv) {
  try { auto p = p3iq2::load_package(argv[1]); std::cout << p.payload.size() << " " << p.reference_checksum; }
  catch (const std::exception &e) { std::cerr << e.what(); return 2; }
}
''')
            subprocess.run(['c++', '-std=c++17', '-O2', '-I', str(ROOT / 'src/compat'), str(source), '-o', str(path / 'check')],
                           check=True, capture_output=True, text=True)
            package = path / 'synthetic-package.bin'
            package.write_bytes(self.data)
            result = subprocess.run([str(path / 'check'), str(package)], check=True, capture_output=True, text=True)
            self.assertEqual(result.stdout, f'811008 {fnv64(self.reference)}')
            data = bytearray(self.data); data[-1] ^= 1; package.write_bytes(data)
            result = subprocess.run([str(path / 'check'), str(package)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('checksum', result.stderr)

    def test_completion_parser_requires_all_real_engine_comparisons(self):
        init = 'INIT mode=compare layer=0 tensor=model.layers.0.self_attn.q_proj.weight K=1536 N=2048 payload=811008 hybrid_prefill_only=1\n'
        calls = ''.join(f'Q_RETURN mode=compare layer=0 M=256 K=1536 N=2048 state=4 call={i} compared_elements=524288 bit_mismatches=0\n' for i in range(1, 12))
        report = completion_evidence(init + calls)
        self.assertEqual(report['completed_layer0_projections'], 11)
        for bad in (calls, init + calls.replace('state=4', 'state=5', 1),
                    init + calls.replace('call=3 ', 'call=2 ', 1),
                    init + calls.replace('bit_mismatches=0', 'bit_mismatches=1', 1)):
            with self.assertRaises(ValueError):
                completion_evidence(bad)
