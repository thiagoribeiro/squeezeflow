"""Resident activation cache: exact streams, hardware limits and honest accounting."""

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
from iq2.batched import batched_traffic
from iq2.cached import cached_traffic, validate_cached, fill_parts, replay_parts
from iq2.cached_operator import IQ2CachedProjection
from iq2.fixtures import random_blocks
from iq2.oracle import Oracle
from scripts.p2_npu import buffer_arguments
from scripts.p3_cached_npu import audit_cache_pair
from scripts.p3_cached_reference import verify_cached_walks


class CachedProjectionTests(unittest.TestCase):
    def test_split_and_single_BD_replays_preserve_whole_A_stream(self):
        for k, n in ((256, 64), (512, 128), (768, 192), (1024, 128)):
            with self.subTest(k=k, n=n):
                verify_cached_walks(random_blocks(n * (k // 256)), 256, k, n, 256, Oracle())

    def test_512KiB_cache_uses_two_BDs_below_each_hardware_limit(self):
        for parts in (fill_parts(256, 1024), replay_parts(256, 1024)):
            self.assertEqual(len(parts), 2)
            self.assertEqual(sum(np.prod(p.sizes) * 2 for p in parts), 512 * 1024)
            for p in parts:
                self.assertLessEqual(np.prod(p.sizes) * 2, 131071 * 4)
        with self.assertRaisesRegex(ValueError, '512 KiB'):
            validate_cached(256, 1280, 1024)
        with self.assertRaisesRegex(ValueError, 'lock credit'):
            validate_cached(256, 1024, 4096)
        with self.assertRaisesRegex(ValueError, 'one M'):
            validate_cached(512, 512, 128)

    def test_DDR_reduction_preserves_internal_stream_and_weight_payload(self):
        old, new = batched_traffic(256, 1024, 1024), cached_traffic(256, 1024, 1024)
        self.assertEqual(old['activation_reads'], 8 * 1024 * 1024)
        self.assertEqual(new['activation_reads'], 512 * 1024)
        self.assertEqual(new['activation_memtile_stream_bytes'], old['activation_reads'])
        self.assertEqual(new['activation_cache_bytes'], 512 * 1024)
        for key in ('IQ2_reads', 'output_writes', 'expanded_weight_DDR', 'synchronized_task_groups'):
            self.assertEqual(new[key], old[key])

    def test_runtime_ABI_stays_A_IQ2_C_with_one_whole_A_transfer(self):
        with set_current_device(NPU2()):
            for mode in ('full', 'transfer'):
                op = IQ2CachedProjection(M=256, K=1024, N=1024, mode=mode)
                self.assertEqual(op.A.obj_shape, (256 * 1024,))
                self.assertEqual(op.A.depth, 1)
                self.assertEqual([b.name for b in op.buffers], ['A', 'packed', 'C'])
                mapping = {b.name: SimpleNamespace(data=np.zeros(b.host_shape, b.host_dtype)) for b in op.buffers}
                args = buffer_arguments(op, mapping)
                self.assertIs(args[0], mapping['A'])
                self.assertIs(args[1], mapping['packed'])
                self.assertIs(args[2], mapping['C'])

    def test_audit_rejects_changed_arithmetic_or_wrong_MemTile_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            entries = []
            for name, cache in (('batched', 0), ('cached', 524288)):
                directory = Path(tmp) / name
                directory.mkdir()
                (directory / 'p33t_test.o').write_bytes(b'same-arithmetic')
                (directory / 'main.pdi').write_bytes(name.encode())
                (directory / 'insts.bin').write_bytes(b'commands')
                (directory / 'input_with_addresses.mlir').write_text(''.join('aiex.dma_' + op + '\n' for op in
                    ('configure_task_for', 'await_task', 'free_task')) * 17)
                entries.append({'image': str(directory / 'final.xclbin'), 'instructions': str(directory / 'insts.bin'),
                                'local_allocation': {'buffers': [{'tile': '0,1', 'bytes': cache}] if cache else []}})
            result = audit_cache_pair(*entries, 524288)
            self.assertTrue(result['external_arithmetic_object_identical'])
            self.assertTrue(result['routing_and_core_synchronization_changed'])
            self.assertEqual(result['cached']['MemTile_cache_bytes'], 524288)
            obj = Path(entries[1]['image']).parent / 'p33t_test.o'
            obj.write_bytes(b'changed-arithmetic')
            with self.assertRaisesRegex(RuntimeError, 'arithmetic kernel'):
                audit_cache_pair(*entries, 524288)
            obj.write_bytes(b'same-arithmetic')
            entries[1]['local_allocation']['buffers'][0]['bytes'] += 1
            with self.assertRaisesRegex(RuntimeError, 'cache allocation'):
                audit_cache_pair(*entries, 524288)
