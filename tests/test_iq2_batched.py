"""Check complete DMA streams and guard the scope of schedule-only comparisons."""

import os
from pathlib import Path
import sys
import tempfile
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
from iq2.batched import batched_taps, batched_traffic, validate_batched
from iq2.batched_operator import IQ2BatchedProjection
from iq2.fixtures import random_blocks
from iq2.oracle import Oracle
from iq2.tiled import tiled_traffic
from iq2.tiled_operator import IQ2TiledProjection
from scripts.p2_npu import buffer_arguments
from scripts.p3_batched_reference import verify_batched_walks
from scripts.p3_batched_npu import audit_schedule_pair


class BatchedProjectionTests(unittest.TestCase):
    def test_single_round_and_repeated_A_stream_match_logical_weights(self):
        for k, n in ((256, 64), (512, 128), (768, 192)):
            with self.subTest(k=k, n=n):
                verify_batched_walks(random_blocks(n * (k // 256)), 256, k, n, 256, Oracle())

    def test_batching_preserves_payload_and_changes_only_group_count(self):
        previous = tiled_traffic(256, 1024, 1024, 256)
        current = batched_traffic(256, 1024, 1024)
        self.assertEqual(previous.pop('synchronized_task_groups'), 16)
        self.assertEqual(current.pop('synchronized_task_groups'), 1)
        self.assertEqual(current, previous)

    def test_rejects_multiple_M_tiles_and_invalid_lane(self):
        with self.assertRaisesRegex(ValueError, 'one M'):
            validate_batched(512, 1024, 1024)
        for lane in (-1, 8):
            with self.assertRaises(ValueError):
                batched_taps(256, 512, 128, lane)

    def test_inherits_unchanged_compute_graph_and_ABI(self):
        self.assertIs(IQ2BatchedProjection.build, IQ2TiledProjection.build)
        with set_current_device(NPU2()):
            for mode in ('full', 'transfer'):
                op = IQ2BatchedProjection(M=256, K=512, N=128, mode=mode)
                self.assertEqual(op.rows, 256)
                self.assertEqual(op.A.obj_shape, (8192,))
                self.assertEqual(op.C.obj_shape, (2048,))
                self.assertEqual([b.name for b in op.buffers], ['A', 'packed', 'C'])
                mapping = {b.name: SimpleNamespace(data=np.zeros(b.host_shape, b.host_dtype)) for b in op.buffers}
                args = buffer_arguments(op, mapping)
                self.assertIs(args[0], mapping['A'])
                self.assertIs(args[1], mapping['packed'])
                self.assertIs(args[2], mapping['C'])

    def test_audit_refuses_changed_compute_or_missing_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            entries = []
            for name, groups in (('grouped', 2), ('batched', 1)):
                directory = Path(tmp) / name
                directory.mkdir()
                (directory / 'main.pdi').write_bytes(b'same-program')
                (directory / 'insts.bin').write_bytes(name.encode())
                ir = ''.join('aiex.dma_' + operation + '\n' for operation in
                             ('configure_task_for', 'await_task', 'free_task')) * (17 * groups)
                (directory / 'input_with_addresses.mlir').write_text(ir)
                entries.append({'image': str(directory / 'final.xclbin'), 'instructions': str(directory / 'insts.bin')})
            result = audit_schedule_pair(*entries, 2)
            self.assertTrue(result['compute_PDI_identical'])
            self.assertEqual(result['grouped']['runtime_tasks']['awaited'], 34)
            directory = Path(entries[1]['image']).parent
            (directory / 'main.pdi').write_bytes(b'different-program')
            with self.assertRaisesRegex(RuntimeError, 'compute image'):
                audit_schedule_pair(*entries, 2)
            (directory / 'main.pdi').write_bytes(b'same-program')
            path = directory / 'input_with_addresses.mlir'
            path.write_text(path.read_text().replace('aiex.dma_await_task', 'missing', 1))
            with self.assertRaisesRegex(RuntimeError, 'awaited'):
                audit_schedule_pair(*entries, 2)
