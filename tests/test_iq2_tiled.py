"""Verify larger tiles change reuse/transfer grouping without changing rows."""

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
from aie.iron.device import NPU2
from aie.utils import set_current_device
from iq2.fixtures import random_blocks
from iq2.oracle import Oracle
from iq2.tiled import MODES, expected_local_bytes, tiled_taps, tiled_traffic, validate_tiled
from iq2.tiled_operator import IQ2TiledProjection
from scripts.p2_npu import buffer_arguments
from scripts.p3_tiled_reference import verify_tiled_walks
from scripts.p3_tiled_npu import summarize_rounds


class TiledProjectionTests(unittest.TestCase):
    def test_each_row_exactly_once_with_multiple_M256_tiles(self):
        raw = random_blocks(64 * 512 // 256)
        for rows in (64, 128, 256):
            with self.subTest(rows=rows):
                verify_tiled_walks(raw, 512, 512, 64, rows, Oracle())

    def test_larger_M_tiles_reduce_weight_redecode_without_hiding_A_traffic(self):
        baseline = tiled_traffic(256, 1024, 1024, 64)
        for rows, factor in ((128, 2), (256, 4)):
            current = tiled_traffic(256, 1024, 1024, rows)
            self.assertEqual(current['IQ2_reads'] * factor, baseline['IQ2_reads'])
            self.assertEqual(current['synchronized_task_groups'] * factor, baseline['synchronized_task_groups'])
            self.assertEqual(current['activation_reads'], baseline['activation_reads'])
            self.assertEqual(current['output_writes'], baseline['output_writes'])
            self.assertEqual(current['expanded_weight_DDR'], 0)
        self.assertEqual(tiled_traffic(256, 1024, 1024, 256)['IQ2_reads'], 270336)
        self.assertEqual([expected_local_bytes(r) for r in (64, 128, 256)], [23840, 36128, 60704])

    def test_diagnostics_and_full_have_identical_external_ABI_and_object_shapes(self):
        with set_current_device(NPU2()):
            for rows in (64, 128, 256):
                for mode in MODES:
                    op = IQ2TiledProjection(M=512, K=512, N=64, rows=rows, mode=mode)
                    self.assertEqual([b.name for b in op.buffers], ['A', 'packed', 'C'])
                    self.assertEqual(op.A.obj_shape, (rows * 32,))
                    self.assertEqual(op.C.obj_shape, (rows * 8,))
                    mapping = {b.name: SimpleNamespace(data=np.zeros(b.host_shape, b.host_dtype)) for b in op.buffers}
                    args = buffer_arguments(op, mapping)
                    self.assertIs(args[0], mapping['A'])
                    self.assertIs(args[1], mapping['packed'])
                    self.assertIs(args[2], mapping['C'])

    def test_invalid_tile_or_mode_is_rejected_before_compilation(self):
        for rows in (0, 96, 512):
            with self.assertRaises(ValueError):
                validate_tiled(256, 512, 64, rows)
        with self.assertRaises(ValueError):
            validate_tiled(128, 512, 64, 256)
        with self.assertRaises(ValueError):
            validate_tiled(256, 512, 64, 128, 'unknown')
        with self.assertRaises(ValueError):
            tiled_taps(256, 512, 64, 0, 1, 256)

    def test_timing_summary_preserves_outliers_and_round_variation(self):
        rounds = [{'dispatch_samples_us': [10, 11, 12], 'dispatch': {'median_us': 11}},
                  {'dispatch_samples_us': [100, 110, 900], 'dispatch': {'median_us': 110}}]
        result = summarize_rounds(rounds)
        self.assertEqual(result['n'], 6)
        self.assertEqual(result['dispatch_pooled_median_us'], 56)
        self.assertEqual(result['round_dispatch_medians_us'], [11, 110])
        self.assertEqual(result['dispatch_max_us'], 900)
        with self.assertRaises(ValueError):
            summarize_rounds([])
        with self.assertRaises(ValueError):
            summarize_rounds([{'dispatch_samples_us': [float('nan')]}])
