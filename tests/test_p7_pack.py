"""P7: IQ2P transcoding is lossless against GGML's own dequantization (host only)."""
from pathlib import Path
import os
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np

GGUF = ROOT / 'artifacts/p4/complete-model/Gemma-4-E2B-it-IQ2_XXS.gguf'


@unittest.skipUnless(GGUF.exists(), 'GGUF checkpoint not present')
class LosslessTranscodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from iq2.compact_gguf import MappedGGUF
        from iq2.gguf_reference import GGUFOracle
        cls.gguf = MappedGGUF(GGUF)
        cls.oracle = GGUFOracle()

    def check(self, name, rows=None):
        from flm_iq2 import pack
        t = self.gguf.tensors[name]; kind = t['ggml_type']; cols, all_rows = t['shape']
        rows = rows or all_rows
        raw = bytes(self.gguf.tensor(name))[:rows * cols // 256 * pack_bytes(kind)]
        grid = pack.tensor_blocks(kind, raw, rows, cols)
        got = pack.decode(grid.reshape(-1, 5120)).reshape(rows // 32, cols // 256, 32, 256)
        got = got.transpose(0, 2, 1, 3).reshape(rows, cols)
        if kind == 16:
            ref = self.oracle.iq2(raw)
        else:
            data = np.frombuffer(raw, np.uint8); ref = np.empty(rows * cols, np.float32)
            self.assertEqual(self.oracle.f(kind, data.ctypes.data, data.size, ref.ctypes.data), 0)
        ref = np.asarray(ref, np.float64).reshape(rows, cols)
        # exact: the transcoded block represents GGML's float32 weights bit for bit
        np.testing.assert_array_equal(got.astype(np.float32), ref.astype(np.float32))
        np.testing.assert_array_equal(got, ref)

    def test_iq2_xxs(self): self.check('blk.20.ffn_down.weight', rows=256)
    def test_iq2_xxs_q(self): self.check('blk.0.attn_q.weight', rows=256)
    def test_q2_k(self): self.check('blk.0.attn_k.weight')
    def test_q4_k(self): self.check('blk.0.attn_v.weight')
    def test_q2_k_down(self): self.check('blk.3.ffn_down.weight', rows=256)


@unittest.skipUnless(GGUF.exists(), 'GGUF checkpoint not present')
class CompactBlockTests(unittest.TestCase):
    """P7.1 compact blocks only move bits: expand(compact(b)) == b."""

    @classmethod
    def setUpClass(cls):
        from iq2.compact_gguf import MappedGGUF
        from flm_iq2 import pack
        g = MappedGGUF(GGUF)
        cls.blocks = {}
        for name in ('blk.0.attn_q.weight', 'blk.0.attn_k.weight', 'blk.0.attn_v.weight', 'blk.2.ffn_down.weight'):
            t = g.tensors[name]; cols, rows = t['shape']; rows = min(rows, 128)
            raw = bytes(g.tensor(name))[:rows * cols // 256 * pack_bytes(t['ggml_type'])]
            cls.blocks[name] = pack.tensor_blocks(t['ggml_type'], raw, rows, cols).reshape(-1, pack.BLOCK)

    def test_one_object(self):
        from flm_iq2 import compact as C
        for name in ('blk.0.attn_q.weight', 'blk.0.attn_k.weight', 'blk.2.ffn_down.weight'):
            b = self.blocks[name]
            np.testing.assert_array_equal(C.expand(C.compact(b)), b)
        with self.assertRaises(ValueError):
            C.compact(self.blocks['blk.0.attn_v.weight'])

    def test_two_objects(self):
        from flm_iq2 import compact as C
        mixed = np.concatenate([self.blocks[n] for n in ('blk.0.attn_q.weight', 'blk.0.attn_k.weight', 'blk.0.attn_v.weight')])
        np.testing.assert_array_equal(C.expand2(C.compact2(mixed)), mixed)

    def test_orders(self):
        from flm_iq2 import compact as C
        rng = np.random.default_rng(0)
        g = rng.integers(0, 256, (4, 6, C.BLOCK), dtype=np.uint8)
        np.testing.assert_array_equal(C.unorder(C.layer_order(g), 4, 6), g)
        g2 = rng.integers(0, 256, (4, 6, 2, C.BLOCK), dtype=np.uint8)
        data = C.layer_order2(g2)
        np.testing.assert_array_equal(C.unorder2(data, 4, 6), g2)
        # one FIFO object = the same object of both bands of a pair
        np.testing.assert_array_equal(data[:2 * C.BLOCK].reshape(2, C.BLOCK), g2[0:2, 0, 0])


def pack_bytes(kind):
    return {16: 66, 10: 84, 12: 144}[kind]


if __name__ == '__main__':
    unittest.main()
