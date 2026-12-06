"""Single-token stream orientation, reuse boundaries, arithmetic and ABI."""

import os
from pathlib import Path
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'), OPENBLAS_NUM_THREADS='2')
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from ml_dtypes import bfloat16
from aie.utils import set_current_device
from aie.iron.device import NPU2
from iq2.fixtures import random_blocks
from iq2.gemv import validate_gemv, gemv_taps, gemv_reference, gemv_traffic, expected_gemv_local_bytes
from iq2.gemv_operator import IQ2GEMV, BF16GEMVControl
from iq2.oracle import Oracle
from scripts.p3_decode_reference import verify_walks, audit_decode


class GEMVTests(unittest.TestCase):
    def test_DMA_decodes_rows_across_K_blocks_N_rounds_and_lanes(self):
        for k, n in ((256, 64), (512, 128), (768, 192)):
            verify_walks(random_blocks(n * k // 256), k, n, Oracle())

    def test_single_token_ABI_has_no_expanded_weight_or_padding_buffer(self):
        with set_current_device(NPU2()):
            op = IQ2GEMV(K=1536, N=2048)
            self.assertEqual([b.name for b in op.buffers], ['A', 'packed', 'C'])
            self.assertEqual(op.A.host_shape, (1536,))
            self.assertEqual(op.C.host_shape, (2048,))
            self.assertEqual(op.packed.host_shape, (811008,))
            self.assertEqual(op.A.obj_shape, (256,))

    def test_invalid_shapes_and_lane_rejected(self):
        for k, n in ((0, 64), (255, 64), (256, 8), (256, 63), (True, 64)):
            with self.assertRaises(ValueError): validate_gemv(k, n)
        for lane in (-1, 8, 0.5):
            with self.assertRaises(ValueError): gemv_taps(512, 128, lane)
        with set_current_device(NPU2()), self.assertRaises(ValueError):
            BF16GEMVControl(K=2048, N=64).resolved()
        with set_current_device(NPU2()), self.assertRaises(ValueError):
            IQ2GEMV(K=512, N=128, mode='unknown').resolved()

    def test_diagnostics_preserve_native_ABI_and_shapes(self):
        with set_current_device(NPU2()):
            full = IQ2GEMV(K=1536, N=2048)
            for mode in ('transfer', 'decode_only', 'mac_only'):
                diagnostic = IQ2GEMV(K=1536, N=2048, mode=mode)
                self.assertEqual([(b.name, b.host_shape, b.obj_shape) for b in diagnostic.buffers],
                                 [(b.name, b.host_shape, b.obj_shape) for b in full.buffers])

    def test_known_dot_products_onehot_zero_and_cancellation(self):
        k, n = 512, 64
        w = np.tile(np.arange(k) % 17 - 8, (n, 1)).astype(bfloat16)
        for pos in (0, 63, 64, 255, 256, 511):
            a = np.zeros(k, bfloat16); a[pos] = 1
            np.testing.assert_array_equal(gemv_reference(a, w), w[:, pos])
        a = np.ones(k, bfloat16)
        np.testing.assert_array_equal(gemv_reference(a, w), w.astype(np.float32).sum(axis=1).astype(bfloat16))
        w[:, 256:] = -w[:, :256]
        np.testing.assert_array_equal(gemv_reference(a, w), np.zeros(n))
        np.testing.assert_array_equal(gemv_reference(np.zeros(k, bfloat16), w), np.zeros(n))
        with self.assertRaises(ValueError): gemv_reference(a.astype(np.float32), w)

    def test_payloads_and_local_state_do_not_expand_weights_in_DDR(self):
        payload = gemv_traffic(1536, 2048)
        self.assertEqual(payload['IQ2_reads'], 811008)
        self.assertEqual(payload['activation_reads'], 98304)
        self.assertEqual(payload['output_writes'], 4096)
        self.assertEqual(payload['expanded_weight_DDR'], 0)
        self.assertEqual(expected_gemv_local_bytes(), 12352)

    def test_source_audit_distinguishes_whole_layer_and_projection_hooks(self):
        audit = audit_decode()
        self.assertFalse(audit['prefill_Q_hook_is_decode_hook'])
        self.assertFalse(audit['isolated_operator_changes_engine'])
        self.assertEqual(set(audit['call_sites']), {'runlist', 'preemptible', 'short_prompt'})
