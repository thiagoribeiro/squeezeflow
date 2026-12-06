"""Candidate decoder identity, aligned-record ABI and actual DMA walks."""

import os
from pathlib import Path
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'), OPENBLAS_NUM_THREADS='2')
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from aie.utils import set_current_device
from aie.iron.device import NPU2
from iq2.fast import align_records, pack_gemv_weights, decoder_stride, HostFastDecoder, decoder_source
from iq2.fixtures import random_blocks, scale_edges
from iq2.gemv import gemv_taps, gemv_traffic, expected_gemv_local_bytes
from iq2.gemv_operator import IQ2GEMV
from iq2.kernel_source import source
from iq2.oracle import Oracle
from iq2.reference import bf16_bits


class FastDecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernels = {name: HostFastDecoder(name) for name in ('unrolled66', 'aligned68')}
        cls.oracle = Oracle()

    def test_record_roundtrip_preserves_every_original_byte(self):
        raw = bytes(range(66)) * 4
        aligned = np.frombuffer(align_records(raw), np.uint8).reshape(-1, 68)
        np.testing.assert_array_equal(aligned[:, 2:4], np.zeros((4, 2)))
        self.assertEqual(align_records(aligned.tobytes(), inverse=True), raw)
        corrupt = aligned.copy(); corrupt[0, 2] = 1
        with self.assertRaises(ValueError): align_records(corrupt.tobytes(), inverse=True)

    def test_same_cpp_decodes_signs_scales_and_zero_exactly(self):
        for raw in (random_blocks(128), scale_edges()):
            expected = bf16_bits(self.oracle(raw))
            for name, kernel in self.kernels.items():
                actual = kernel(align_records(raw) if name == 'aligned68' else raw)
                np.testing.assert_array_equal(actual, expected)

    def test_candidate_DMA_reconstructs_every_logical_weight(self):
        k, n = 512, 128
        raw = random_blocks(n * k // 256)
        expected = bf16_bits(self.oracle(raw)).reshape(n, k)
        for name, kernel in self.kernels.items():
            stride = decoder_stride(name)
            packed = pack_gemv_weights(raw, k, n, name)
            self.assertEqual(pack_gemv_weights(packed, k, n, name, inverse=True).tobytes(), raw)
            recovered = np.zeros_like(expected)
            counts = np.zeros(n, np.int64)
            for lane in range(8):
                _, q, c = gemv_taps(k, n, lane, stride=stride)
                stream = q.gather(packed).reshape(n // 64, k // 256, 8 * stride)
                rows = c.gather(np.arange(n)).reshape(n // 64, 8)
                for nr in range(n // 64):
                    for kb in range(k // 256):
                        recovered[rows[nr], kb * 256:(kb + 1) * 256] = kernel(stream[nr, kb].tobytes()).reshape(8, 256)
                counts += c.access_count()
            np.testing.assert_array_equal(recovered, expected)
            np.testing.assert_array_equal(counts, np.ones(n))

    def test_original_decoder_source_stays_exact(self):
        self.assertEqual(decoder_source('vector'), source('ggml66', 'vector', target='aie'))

    def test_payload_and_scratch_overhead_are_explicit(self):
        self.assertEqual(gemv_traffic(1536, 2048, stride=68)['IQ2_reads'], 835584)
        self.assertEqual(expected_gemv_local_bytes(68), 12384)
        with set_current_device(NPU2()):
            op = IQ2GEMV(K=1536, N=2048, decoder='aligned68')
            self.assertEqual(op.packed.obj_shape, (544,))
            self.assertEqual(op.packed.host_shape, (835584,))
            self.assertEqual([b.name for b in op.buffers], ['A', 'packed', 'C'])

    def test_invalid_records_decoder_and_padding_rejected(self):
        with self.assertRaises(ValueError): decoder_stride('unknown')
        with self.assertRaises(ValueError): align_records(bytes(65))
        with self.assertRaises(ValueError): self.kernels['aligned68'](bytes(68))
        with self.assertRaises(ValueError): pack_gemv_weights(bytes(67), 256, 64, 'aligned68')
