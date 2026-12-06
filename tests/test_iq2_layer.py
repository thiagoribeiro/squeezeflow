"""Tagged IQ2 frames, SDK stream splitting and unchanged whole-layer gates."""

import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'), OPENBLAS_NUM_THREADS='2')
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from ml_dtypes import bfloat16
from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE
from iron.operators.flm.layer.design import LayerDims, LayerType
from iron.operators.flm.layer import reference as sdk
from iq2.layer_frames import FRAME_BYTES, HEADER, MAGIC, SCRATCH_BYTES, pack_layer_q, unpack_layer_q, frame_offset
from iq2.layer_checks import official_limits, check_outputs
from iq2.layer_reference import _parse, _matvec
from iq2.fixtures import random_blocks
from iq2.gemv import gemv_reference
from iq2.oracle import Oracle
from iq2.reference import bf16_bits


class LayerFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dims = LayerDims(FLM_GEMMA4_E2B_DECODE, LayerType.SWA)
        cls.raw = random_blocks(2048 * 1536 // 256)
        cls.base = np.zeros(2 * sum(w.size for w in cls.dims.weights.values()), np.uint8)
        cls.mixed = pack_layer_q(cls.base, cls.raw, cls.dims)

    def test_roundtrip_and_other_projections_preserved(self):
        self.assertEqual(unpack_layer_q(self.mixed, self.dims), self.raw)
        q_end = 2048 // 32 * 6 * FRAME_BYTES
        np.testing.assert_array_equal(self.mixed[q_end:], self.base[q_end:])
        self.assertEqual(HEADER.size, 32)
        self.assertEqual(SCRATCH_BYTES, 13120)

    def test_actual_SDK_paired_transfer_offsets_deliver_correct_rows(self):
        records = np.frombuffer(self.raw, np.uint8).reshape(2048, 6, 66)
        seen = np.zeros((64, 6), np.int32)
        stripe = 6 * FRAME_BYTES
        for rnd in range(4):
            for group in range(4):
                for half in (0, 1):
                    # SDK move_weights: 2 stripes per leg, split consecutive
                    # frames between the pair of consumers on the memtile.
                    off = (rnd * 16 + group * 4 + 2 * half) * stripe
                    stream = self.mixed[off:off + 2 * stripe].reshape(6, 2, FRAME_BYTES)
                    for kb in range(6):
                        for peer in (0, 1):
                            rb = rnd * 16 + group * 4 + 2 * half + peer
                            frame = stream[kb, peer]
                            self.assertEqual(HEADER.unpack_from(frame), (MAGIC, 1, 16, 32, 256, kb, 6))
                            np.testing.assert_array_equal(frame[32:32 + 2112].reshape(32, 66), records[rb * 32:(rb + 1) * 32, kb])
                            seen[rb, kb] += 1
        np.testing.assert_array_equal(seen, np.ones((64, 6)))

    def test_corruption_shape_and_padding_rejected(self):
        for offset in (0, 16, 28, 32 + 2112):
            corrupt = self.mixed.copy(); corrupt[offset] ^= 1
            with self.assertRaises(ValueError): unpack_layer_q(corrupt, self.dims)
        with self.assertRaises(ValueError): unpack_layer_q(self.mixed[:FRAME_BYTES], self.dims)
        with self.assertRaises(ValueError): pack_layer_q(self.base, self.raw, LayerDims(FLM_GEMMA4_E2B_DECODE, LayerType.GLOBAL))

    def test_tagged_reference_uses_GGML_weights_and_SDK_globals_stay_intact(self):
        parser, dot = sdk.parse_q4nx, sdk.q4_matvec
        codes, scales, mins = _parse(self.mixed, 0, 2048, 1536)
        a = np.random.default_rng(42).standard_normal(1536).astype(bfloat16)
        w = bf16_bits(Oracle()(self.raw)).view(bfloat16).reshape(2048, 1536)
        np.testing.assert_array_equal(_matvec(a, codes, scales, mins), gemv_reference(a, w).astype(np.float64))
        self.assertIs(sdk.parse_q4nx, parser)
        self.assertIs(sdk.q4_matvec, dot)

    def test_official_gates_reject_other_rows_and_nonfinite_outputs(self):
        self.assertEqual(official_limits()['relative_L2_x'], 0.01)
        dims = SimpleNamespace(geometry=SimpleNamespace(model_dim=4), dk=2, skip=False,
                               kv_rows=lambda max_l: 8, kv_row=lambda context_len: context_len % 8)
        x = np.ones(12, bfloat16); kv = np.ones(32, bfloat16)
        self.assertEqual(check_outputs(dims, 2, 8, x, kv, x, kv), {'x': 0.0, 'k': 0.0, 'v': 0.0})
        for target, index, value in (('x', 4, 2), ('kv', 0, 2), ('x', 0, np.nan), ('x', 0, 2)):
            gx, gkv = x.copy(), kv.copy()
            (gx if target == 'x' else gkv)[index] = value
            with self.assertRaises(AssertionError): check_outputs(dims, 2, 8, gx, gkv, x, kv)
