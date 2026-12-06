"""Projection orientation, shared-exponent grouping and opaque byte layouts."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from ml_dtypes import bfloat16
from aie.utils import bfp, set_current_device
from aie.iron.device import NPU2
from iron.operators.flm.packing import pack_b
from iq2.projection import reorder_bfp, check_shape
from iq2.bfp_operator import BFPEncode, IQ2ToBFP
from scripts.p2_npu import buffer_arguments


class ProjectionPackingTests(unittest.TestCase):
    def test_asymmetric_matrices_match_sdk_and_recover_all_bytes(self):
        rng = np.random.default_rng(73)
        for k, n, ct_k in [(512, 64, 16), (512, 128, 16), (1024, 128, 32)]:
            w = rng.standard_normal((n, k)).astype(bfloat16)
            linear = bfp.encode(w.astype(np.float32), rounding='floor').reshape(-1)
            packed = reorder_bfp(linear, k, n, ct_k=ct_k)
            golden = pack_b(w.T, 256, 64, 8, 8, ct_k, bfp16=True, round_conv_even=False)
            np.testing.assert_array_equal(packed, golden)
            np.testing.assert_array_equal(reorder_bfp(packed, k, n, ct_k=ct_k, inverse=True), linear)

    def test_permutation_preserves_arbitrary_nine_byte_records(self):
        rng = np.random.default_rng(9)
        raw = rng.integers(0, 256, 512 * 128 // 8 * 9, dtype=np.uint8)
        packed = reorder_bfp(raw, 512, 128)
        np.testing.assert_array_equal(reorder_bfp(packed, 512, 128, inverse=True), raw)
        self.assertEqual(sorted(map(bytes, raw.reshape(-1, 9))), sorted(map(bytes, packed.reshape(-1, 9))))

    def test_bad_shapes_sizes_and_dtypes_rejected(self):
        for k, n in [(513, 128), (512, 127), (0, 128)]:
            with self.assertRaises(ValueError):
                check_shape(k, n)
        for data in (np.zeros(512 * 128 // 8 * 9 - 1, np.uint8),
                     np.zeros(512 * 128 // 8 * 9, np.uint16)):
            with self.assertRaises(ValueError):
                reorder_bfp(data, 512, 128)

    def test_known_shared_exponent_and_signed_mantissas(self):
        values = np.array([1, -1, 0, .5, -.5, 1.984375, -1.984375, 0], dtype=bfloat16)
        words = np.tile(values.view(np.uint16), 128)
        with set_current_device(NPU2()):
            packed = BFPEncode().reference(words)
        expected_block = np.array([127, 64, 192, 0, 32, 224, 127, 129, 0], dtype=np.uint8)
        np.testing.assert_array_equal(packed, np.tile(expected_block, 128))

    def test_signed_zero_groups_have_zero_mantissas(self):
        words = np.tile(np.array([0, 0x8000], dtype=np.uint16), 512)
        with set_current_device(NPU2()):
            actual = BFPEncode().reference(words)
        np.testing.assert_array_equal(actual, np.zeros(1152, np.uint8))

    def test_bfp_block_units_and_inherited_output_argument_order(self):
        with set_current_device(NPU2()):
            op = IQ2ToBFP(nblocks=4)
            self.assertEqual(op.output.host_shape, (1152,))
            self.assertEqual(op.output.obj_shape, (128,))
            packed = SimpleNamespace(data=np.zeros(264, np.uint8))
            output = SimpleNamespace(data=np.zeros(1152, np.uint8))
            args = buffer_arguments(op, {'packed': packed, 'output': output})
            self.assertIs(args[0], output)
            self.assertIs(args[1], packed)
            with self.assertRaises(ValueError):
                buffer_arguments(op, {'packed': packed, 'output': SimpleNamespace(data=np.zeros(128, np.uint8))})


if __name__ == '__main__':
    unittest.main()
