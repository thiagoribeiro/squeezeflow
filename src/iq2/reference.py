"""Little-endian IQ2_XXS and private soa74-v1, preserving represented values.

One SoA block is d[2], grid_indices[32], expanded_signs[32], subscales[8].
Decoders reject nonfinite scales. Repacking is bit-preserving, including scale
bits, and may archive nonfinite scales; such data cannot be dispatched.
"""

from functools import lru_cache
import struct
import numpy as np

from .sources import table

GGML_BYTES = 66
SOA_BYTES = 74
WEIGHTS = 256


@lru_cache
def codebooks():
    signs = np.array(table('uint8_t', 'ksigns_iq2xs', 128), dtype=np.uint8)
    grid = b''.join(struct.pack('<Q', v) for v in table('uint64_t', 'iq2xxs_grid', 256))
    return np.frombuffer(grid, np.uint8).reshape(256, 8), signs


def blocks(data, stride):
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError('Packed weights must be a byte buffer')
    view = np.frombuffer(data, np.uint8)
    if not view.size or view.size % stride:
        raise ValueError(f'Expected a nonempty multiple of {stride} bytes')
    return view.reshape(-1, stride)


def components_ggml(data):
    raw = blocks(data, GGML_BYTES)
    groups = raw[:, 2:].reshape(-1, 8, 8)
    metadata = groups[:, :, 4:].copy().view('<u4').reshape(-1, 8)
    selectors = ((metadata[:, :, None] >> (7 * np.arange(4, dtype=np.uint32))) & 127).astype(np.uint8)
    return raw[:, :2], groups[:, :, :4].reshape(-1, 32), selectors.reshape(-1, 32), (metadata >> 28).astype(np.uint8)


def repack_soa(data):
    scale, indices, selectors, subscales = components_ggml(data)
    _, signs = codebooks()
    return np.concatenate([scale, indices, signs[selectors], subscales], axis=1).tobytes()


def components_soa(data):
    raw = blocks(data, SOA_BYTES)
    masks, subscales = raw[:, 34:66], raw[:, 66:74]
    _, signs = codebooks()
    selectors = masks & 127
    if not np.array_equal(signs[selectors], masks):
        raise ValueError('Expanded sign mask does not belong to the GGML table')
    if np.any(subscales > 15):
        raise ValueError('Subscale must be a four-bit value')
    return raw[:, :2], raw[:, 2:34], masks, subscales


def restore_ggml(data):
    scale, indices, masks, subscales = components_soa(data)
    selectors = (masks & 127).reshape(-1, 8, 4).astype(np.uint32)
    metadata = (selectors << (7 * np.arange(4, dtype=np.uint32))).sum(axis=2, dtype=np.uint32)
    metadata |= subscales.astype(np.uint32) << 28
    groups = np.concatenate([indices.reshape(-1, 8, 4), np.ascontiguousarray(metadata, dtype='<u4').view(np.uint8).reshape(-1, 8, 4)], axis=2)
    return np.concatenate([scale, groups.reshape(-1, 64)], axis=1).tobytes()


def decoded(scale, indices, masks, subscales):
    d = scale.copy().view('<f2').reshape(-1).astype(np.float32)
    if not np.isfinite(d).all():
        raise ValueError('Nonfinite IQ2 block scale is not executable')
    grid, _ = codebooks()
    group_scale = (d[:, None] * (subscales.astype(np.float32) + np.float32(0.5))) * np.float32(0.25)
    values = grid[indices].astype(np.float32).reshape(-1, 8, 4, 8)
    values *= group_scale[:, :, None, None]
    negative = (masks[:, :, None] & (1 << np.arange(8, dtype=np.uint8))) != 0
    values *= np.where(negative, np.float32(-1), np.float32(1)).reshape(-1, 8, 4, 8)
    return values.reshape(-1)


def decode_ggml(data):
    scale, indices, selectors, subscales = components_ggml(data)
    return decoded(scale, indices, codebooks()[1][selectors], subscales)


def decode_soa(data):
    return decoded(*components_soa(data))


def bf16_bits(values):
    """Explicit IEEE BF16 round-to-nearest, ties-to-even, for finite float32."""
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('BF16 conversion requires finite inputs')
    raw = values.view(np.uint32)
    return ((raw + np.uint32(0x7fff) + ((raw >> 16) & 1)) >> 16).astype(np.uint16)
