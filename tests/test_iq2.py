"""IQ2 representation, numerical boundaries and bounded real-fixture I/O."""

import io
import struct
import sys
import unittest
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from iq2.fixtures import make_blocks, random_blocks, scale_edges
from iq2.reference import decode_ggml, decode_soa, repack_soa, restore_ggml, bf16_bits
from iq2.oracle import Oracle
from iq2.kernel_source import HostKernel
from iq2.gguf_fixture import HttpRanges, extract


def text(value):
    encoded = value.encode()
    return struct.pack('<Q', len(encoded)) + encoded


def gguf(raw, alignment=32, kind=16):
    # Two tensors: skip an earlier non-IQ2 tensor; respect relative offsets
    # and a string array in metadata, matching real tokenizer metadata.
    data = b'GGUF' + struct.pack('<IQQ', 3, 2, 2)
    data += text('general.alignment') + struct.pack('<II', 4, alignment)
    data += text('tokenizer.ggml.tokens') + struct.pack('<IIQ', 9, 8, 2) + text('a') + text('b')
    data += text('skip') + struct.pack('<I Q I Q', 1, 256, 0, 0)
    data += text('blk.0.attn_q.weight') + struct.pack('<I QQ I Q', 2, 256, 4, kind, 1024)
    data += bytes((-len(data)) % alignment)
    return data + bytes(1024) + raw


class RepresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracle = Oracle()
        cls.kernels = {layout: HostKernel(layout) for layout in ('ggml66', 'soa74')}

    def test_scale_edges_match_original_c_including_signed_zero(self):
        raw = scale_edges()
        golden = self.oracle(raw)
        target = golden.astype(bfloat16).view(np.uint16)
        np.testing.assert_array_equal(decode_ggml(raw).view('u4'), golden.view('u4'))
        np.testing.assert_array_equal(decode_soa(repack_soa(raw)).view('u4'), golden.view('u4'))
        for layout, packed in [('ggml66', raw), ('soa74', repack_soa(raw))]:
            np.testing.assert_array_equal(self.kernels[layout](packed), target)
        self.assertEqual(set(target[:512]), {0, 0x8000})

    def test_round_trip_preserves_all_scale_bits_even_nonfinite(self):
        raw = make_blocks(np.arange(65536, dtype=np.uint16),
                          np.zeros((65536, 32), np.uint8),
                          np.zeros((65536, 32), np.uint8),
                          np.zeros((65536, 8), np.uint8))
        self.assertEqual(restore_ggml(repack_soa(raw)), raw)

    def test_multitile_matches_oracle(self):
        raw = random_blocks(12, seed=19)
        np.testing.assert_array_equal(decode_ggml(raw).view('u4'), self.oracle(raw).view('u4'))
        self.assertEqual(restore_ggml(repack_soa(raw)), raw)

    def test_nonfinite_scales_cannot_be_decoded(self):
        for bits in (0x7c00, 0xfc00, 0x7e01):
            raw = bytearray(random_blocks(4))
            raw[:2] = struct.pack('<H', bits)
            for decoder, packed in [(decode_ggml, raw), (decode_soa, repack_soa(raw))]:
                with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                    decoder(packed)

    def test_invalid_lengths_and_expanded_metadata_rejected(self):
        for decoder, length in [(decode_ggml, 66), (decode_soa, 74),
                                (repack_soa, 66), (restore_ggml, 74)]:
            for data in (b'', bytes(length - 1), bytes(length + 1)):
                with self.assertRaises(ValueError):
                    decoder(data)
        soa = bytearray(repack_soa(random_blocks(4)))
        soa[34] ^= 128  # seven-bit selector unchanged, parity now invalid
        with self.assertRaisesRegex(ValueError, 'sign mask'):
            restore_ggml(soa)
        soa = bytearray(repack_soa(random_blocks(4)))
        soa[66] = 16
        with self.assertRaisesRegex(ValueError, 'four-bit'):
            decode_soa(soa)

    def test_bf16_round_ties_even_and_preserve_negative_zero(self):
        bits = np.array([0x3f808000, 0x3f818000, 0xbf808000, 0xbf818000, 0x80000000], dtype='u4')
        np.testing.assert_array_equal(bf16_bits(bits.view('f4')),
                                      np.array([0x3f80, 0x3f82, 0xbf80, 0xbf82, 0x8000], dtype='u2'))

    def test_kernel_rejects_incomplete_tile(self):
        with self.assertRaisesRegex(ValueError, 'four blocks'):
            self.kernels['ggml66'](random_blocks(1))


class FixtureReaderTests(unittest.TestCase):
    def test_extract_real_format_offsets_alignment_and_metadata(self):
        raw = random_blocks(4)
        for alignment in (32, 64):
            data = gguf(raw, alignment)
            actual, report = extract(io.BytesIO(data))
            self.assertEqual(actual, raw)
            self.assertEqual(report['absolute_offset'], len(data) - len(raw))
            self.assertEqual(report['shape'], [256, 4])

    def test_invalid_or_incomplete_gguf_rejected(self):
        data = gguf(random_blocks(4))
        for invalid in (b'', b'FUGG' + data[4:], data[:-1], gguf(random_blocks(4), kind=17)):
            with self.assertRaises((ValueError, EOFError)):
                extract(io.BytesIO(invalid))
        with self.assertRaisesRegex(ValueError, 'alignment'):
            extract(io.BytesIO(gguf(random_blocks(4), alignment=3)))

    def test_range_cache_and_boundary(self):
        content = bytes(i % 251 for i in range(150000))

        class Opener:
            calls = 0

            def open(self, request, timeout):
                self.calls += 1
                start, end = map(int, request.get_header('Range')[6:].split('-'))
                end = min(end, len(content) - 1)
                response = io.BytesIO(content[start:end + 1])
                response.status = 206
                response.headers = {'Content-Range': f'bytes {start}-{end}/{len(content)}'}
                return response

        opener = Opener()
        reader = HttpRanges('https://example.com/resolve/pin/model.gguf', opener)
        reader.seek(65530)
        self.assertEqual(reader.read(20), content[65530:65550])
        reader.seek(0)
        self.assertEqual(reader.read(10), content[:10])
        self.assertEqual(opener.calls, 2)
        reader.seek(len(content) - 5)
        self.assertEqual(reader.read(10), content[-5:])

    def test_refuse_full_download_and_wrong_range(self):
        class Opener:
            def __init__(self, status, interval):
                self.status, self.interval = status, interval

            def open(self, request, timeout):
                response = io.BytesIO(b'')
                response.status = self.status
                response.headers = {'Content-Range': self.interval}
                return response

        for opener in (Opener(200, ''), Opener(206, 'bytes 1-65536/100000')):
            with self.assertRaises(RuntimeError):
                HttpRanges('https://example.com/model', opener).read(1)


if __name__ == '__main__':
    unittest.main()
