"""Grouped rounding, codebook assumptions and diagnostic stream semantics."""

import hashlib
import io
import json
from pathlib import Path
import sys
import struct
import unittest
import numpy as np
from ml_dtypes import bfloat16

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from iq2.reference import codebooks, repack_soa
from iq2.fixtures import random_blocks, scale_edges, cartesian
from iq2.kernel_source import HostKernel, source
from iq2.oracle import Oracle
from iq2.consumer import HostConsumer, signature
from iq2.gguf_fixture import extract


class OptimizedRepresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracle = Oracle()
        cls.kernels = {(layout, variant): HostKernel(layout, variant)
                       for layout in ('ggml66', 'soa74') for variant in ('grouped', 'vector')}

    def test_three_magnitude_assumption_and_cartesian_values(self):
        self.assertEqual(set(codebooks()[0].reshape(-1).tolist()), {8, 25, 43})
        raw = cartesian()
        golden = self.oracle(raw).astype(bfloat16).view(np.uint16)
        for layout, packed in [('ggml66', raw), ('soa74', repack_soa(raw))]:
            for variant in ('grouped', 'vector'):
                np.testing.assert_array_equal(self.kernels[layout, variant](packed), golden)

    def test_sign_zero_subnormal_extreme_and_tile_boundaries(self):
        for raw in (scale_edges(), random_blocks(12, seed=11)):
            golden = self.oracle(raw).astype(bfloat16).view(np.uint16)
            for layout, packed in [('ggml66', raw), ('soa74', repack_soa(raw))]:
                for variant in ('grouped', 'vector'):
                    np.testing.assert_array_equal(self.kernels[layout, variant](packed), golden)

    def test_scalar_control_source_preserved_and_targets_distinct(self):
        decision = json.loads((ROOT / 'artifacts/p1/p1-decision.json').read_text())
        self.assertEqual(hashlib.sha256((ROOT / 'src/iq2/kernel.cc').read_bytes()).hexdigest(),
                         decision['source_snapshot_sha256_at_review']['src/iq2/kernel.cc'])
        self.assertEqual(source('ggml66'), source('ggml66', 'scalar', target='aie'))
        self.assertIn('#define IQ2_VECTOR_AIE 1', source('ggml66', 'vector', target='aie'))
        self.assertIn('#define IQ2_VECTOR_AIE 0', source('ggml66', 'vector', target='host'))


class LocalConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.consumer = HostConsumer()

    def test_order_weighted_overflow_and_repeated_reset(self):
        words = (np.arange(3072, dtype=np.uint32) * 97).astype(np.uint16)
        expected = np.array([sum(int(words[i]) * (i + 1) for i in range(lane, len(words), 8)) % 2**32
                             for lane in range(8)], dtype=np.uint32)
        np.testing.assert_array_equal(signature(words), expected)
        for _ in range(3):
            np.testing.assert_array_equal(self.consumer(words), expected)
        reordered = words.reshape(3, 1024)[::-1].copy().reshape(-1)
        self.assertFalse(np.array_equal(signature(reordered), expected))
        np.testing.assert_array_equal(self.consumer(reordered), signature(reordered))

    def test_incomplete_tiles_rejected(self):
        for words in ([], [1], np.zeros(1023, dtype=np.uint16)):
            for function in (signature, self.consumer):
                with self.assertRaises(ValueError):
                    function(words)


class LargerFixtureTests(unittest.TestCase):
    def test_extract_full_4096_block_tensor_with_bounded_payload(self):
        raw = random_blocks(4096)
        name = b'blk.0.attn_k.weight'
        header = b'GGUF' + struct.pack('<IQQQ', 3, 1, 0, len(name)) + name
        header += struct.pack('<IQQIQ', 2, 1024, 1024, 16, 0)
        data = header + bytes((-len(header)) % 32) + raw
        actual, metadata = extract(io.BytesIO(data), nblocks=4096)
        self.assertEqual(actual, raw)
        self.assertEqual(metadata['bytes'], 270336)
        self.assertEqual(metadata['shape'], [1024, 1024])


if __name__ == '__main__':
    unittest.main()
