"""Compressed-cache identity and transfer ordering for the bounded kernel."""

import os
from pathlib import Path
import sys
import unittest
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from aie.utils import set_current_device
from aie.iron.device import NPU2
from iq2.fused import pack_iq2_tiles, input_taps, traffic_bytes, validate_shape
from iq2.fused_operator import IQ2FusedProjection
from iq2.fixtures import random_blocks
from iq2.oracle import Oracle
from scripts.p3_fused_reference import verify_walks
from scripts.p2_npu import buffer_arguments
from scripts.p3_fused_npu import local_allocation


class FusedDataflowTests(unittest.TestCase):
    def test_original_records_preserved_and_inverse_exact(self):
        raw = random_blocks(16 * 512 // 256)
        packed = pack_iq2_tiles(raw, 512, 16)
        self.assertEqual(packed.nbytes, len(raw))
        np.testing.assert_array_equal(packed.reshape(2, 2, 8, 66)[0, 1],
                                      np.frombuffer(raw, np.uint8).reshape(16, 2, 66)[:8, 1])
        self.assertEqual(pack_iq2_tiles(packed, 512, 16, inverse=True).tobytes(), raw)

    def test_multiblock_multimtile_transfers_decode_correct_rows(self):
        raw = random_blocks(16 * 512 // 256)
        verify_walks(raw, 128, 512, 16, Oracle())

    def test_activation_broadcast_reduces_DDR_without_changing_Q_or_C(self):
        serial, parallel = [traffic_bytes(256, 1024, 1024, lanes) for lanes in (1, 8)]
        self.assertEqual(serial['activation_reads'], 8 * parallel['activation_reads'])
        self.assertEqual(serial['IQ2_reads'], parallel['IQ2_reads'])
        self.assertEqual(serial['output_writes'], parallel['output_writes'])
        self.assertEqual(parallel['expanded_weight_DDR'], 0)

    def test_invalid_geometry_or_payload_rejected(self):
        for shape in [(63, 512, 128, 8), (64, 511, 128, 8), (64, 512, 127, 8), (64, 512, 128, 3)]:
            with self.assertRaises(ValueError):
                validate_shape(*shape)
        with self.assertRaises(ValueError):
            pack_iq2_tiles(bytes(527), 256, 8)
        with self.assertRaises(ValueError):
            input_taps(64, 256, 8, 1, 0)

    def test_runtime_ABI_has_no_expanded_weights_buffer(self):
        with set_current_device(NPU2()):
            op = IQ2FusedProjection(M=64, K=256, N=64, lanes=8)
            self.assertEqual([b.name for b in op.buffers], ['A', 'packed', 'C'])
            tensors = {b.name: SimpleNamespace(data=np.zeros(b.host_shape, dtype=b.host_dtype)) for b in op.buffers}
            args = buffer_arguments(op, tensors)
            self.assertIs(args[0], tensors['A'])
            self.assertIs(args[1], tensors['packed'])
            self.assertIs(args[2], tensors['C'])
            self.assertEqual(op.A.lanes, 1)
            self.assertEqual(op.packed.lanes, 8)

    def test_lowered_allocation_counts_float_state_and_opaque_bfp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            ir = '''%tile = aie.tile(0, 2)
%a = aie.buffer(%tile) : memref<2048xui16>
%q = aie.buffer(%tile) : memref<528xui8>
%b = aie.buffer(%tile) : memref<256x!aiex.bfp<"v8bfp16ebs8">>
%s = aie.buffer(%tile) : memref<512xf32>
%bf = aie.buffer(%tile) : memref<16xbf16>
%reserve = aie.buffer(%tile) {core_data} : memref<4096xi8>
} {data_size = 4096 : i32, measured_data_size = 640 : i32}
'''
            (path / 'input_with_addresses.mlir').write_text(ir)
            result = local_allocation(path / 'final.xclbin')
            self.assertEqual(result['core_buffer_payload_bytes'], [9008])
            self.assertEqual(result['core_data_reserve_bytes'], [4096])
            self.assertEqual(result['total_buffer_payload_bytes'], 9008)
            self.assertEqual(result['total_declared_local_bytes'], 13104)
            (path / 'input_with_addresses.mlir').write_text(ir.replace('512xf32', '512xf64'))
            with self.assertRaisesRegex(ValueError, 'dtype'):
                local_allocation(path / 'final.xclbin')
