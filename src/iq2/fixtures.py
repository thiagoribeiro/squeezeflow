"""Synthetic fixtures; none of these bytes are claimed to be model weights."""

import numpy as np
import hashlib
import json
from pathlib import Path


def make_blocks(scale_bits, indices, selectors, subscales):
    indices = np.asarray(indices)
    selectors = np.asarray(selectors)
    subscales = np.asarray(subscales)
    if indices.ndim != 2 or indices.shape[1] != 32 or selectors.shape != indices.shape:
        raise ValueError('Expected 32 grid/sign selectors per block')
    n = indices.shape[0]
    if subscales.shape != (n, 8):
        raise ValueError('Expected eight subscales per block')
    for values, limit in [(indices, 255), (selectors, 127), (subscales, 15)]:
        if np.any(values < 0) or np.any(values > limit):
            raise ValueError('Fixture selector is out of range')
    metadata = (selectors.astype(np.uint32).reshape(n, 8, 4) << (7 * np.arange(4, dtype=np.uint32))).sum(axis=2, dtype=np.uint32)
    metadata |= subscales.astype(np.uint32) << 28
    groups = np.concatenate([indices.astype(np.uint8).reshape(n, 8, 4), np.ascontiguousarray(metadata, dtype='<u4').view(np.uint8).reshape(n, 8, 4)], axis=2)
    scale = np.broadcast_to(np.asarray(scale_bits, dtype='<u2'), (n,)).copy().view(np.uint8).reshape(n, 2)
    return np.concatenate([scale, groups.reshape(n, 64)], axis=1).tobytes()


def cartesian():
    # One eight-weight vector per (subscale, grid, sign); 32 vectors/block.
    ids = np.arange(256 * 128 * 16, dtype=np.uint32).reshape(-1, 32)
    return make_blocks(0x3c00, (ids // 128) % 256, ids % 128, (ids[:, ::4] // (128 * 256)))


def finite_scales():
    bits = np.arange(65536, dtype=np.uint16)
    bits = bits[(bits & 0x7c00) != 0x7c00]
    n = bits.size
    index = np.broadcast_to(np.arange(32, dtype=np.uint8) * 7, (n, 32))
    signs = np.broadcast_to((np.arange(32, dtype=np.uint8) * 11) & 127, (n, 32))
    scale = np.broadcast_to(np.arange(8, dtype=np.uint8) * 2, (n, 8))
    return make_blocks(bits, index, signs, scale)


def random_blocks(count, seed=42):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 65536, count, dtype=np.uint16)
    bits[(bits & 0x7c00) == 0x7c00] ^= np.uint16(0x0400)
    return make_blocks(bits, rng.integers(0, 256, (count, 32)),
                       rng.integers(0, 128, (count, 32)), rng.integers(0, 16, (count, 8)))


def scale_edges():
    bits = np.array([0, 0x8000, 1, 0x8001, 0x3ff, 0x83ff,
                     0x400, 0x8400, 0x3c00, 0xbc00, 0x7bff, 0xfbff], dtype='<u2')
    raw = np.frombuffer(random_blocks(len(bits)), np.uint8).copy().reshape(-1, 66)
    raw[:, :2] = bits.view(np.uint8).reshape(-1, 2)
    return raw.tobytes()


def finite_scale_subscales():
    """Every finite FP16 scale with all 16 subscales, including all magnitudes."""
    bits = np.arange(65536, dtype=np.uint16)
    bits = bits[(bits & 0x7c00) != 0x7c00]
    n = len(bits)
    indices = np.broadcast_to(np.arange(32, dtype=np.uint8) * 7, (n, 32))
    signs = np.broadcast_to((np.arange(32, dtype=np.uint8) * 11) & 127, (n, 32))
    return b''.join(make_blocks(bits, indices, signs,
                               np.broadcast_to(np.arange(offset, offset + 8), (n, 8)))
                    for offset in (0, 8))


def real_fixture(directory):
    directory = Path(directory)
    raw = (directory / 'iq2-xxs.bin').read_bytes()
    report = json.loads((directory / 'provenance.json').read_text())
    if (report.get('origin') != 'real_gguf' or report.get('bytes') != len(raw)
            or report.get('blocks', 0) * 66 != len(raw)
            or hashlib.sha256(raw).hexdigest() != report.get('sha256')):
        raise ValueError('Real fixture provenance/hash mismatch')
    return raw
