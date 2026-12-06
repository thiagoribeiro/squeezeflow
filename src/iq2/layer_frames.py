"""Explicit IQ2-Q frames for a correctness bridge on the SDK decode transport.

The 5120-byte transport slots are retained. This is not the compact loader
and makes no layer RAM-saving claim. Only Q's slots may contain this tag.
"""

import struct
import numpy as np

from .prefill_package import K, N

FRAME_BYTES, ROWS, COLS = 5120, 32, 256
HEADER = struct.Struct('<8s6I')
# Starts with two BF16 NaNs, so valid finite Q4NX scales cannot carry the tag.
MAGIC = b'\xc1\x7f\xc1\x7fIQ2Q'
SUM_BYTES, PARTIAL_BYTES, WEIGHT_BYTES, OUT_BYTES = 768, 8192, 4096, 64
SCRATCH_BYTES = SUM_BYTES + PARTIAL_BYTES + WEIGHT_BYTES + OUT_BYTES


def check_dims(dims):
    if (str(dims.geometry) != 'gemma4_e2b' or not dims.swa or dims.skip
            or dims.geometry.model_dim != K or dims.dq != N):
        raise ValueError('The bridge currently accepts only E2B non-skip SWA Q K1536/N2048')


def frame_offset(row_band, kb, *, k=K):
    # Two adjacent 32-row bands interleave by K256, as the SDK split FIFO.
    return ((row_band // 2) * (k // COLS) * 2 + kb * 2 + row_band % 2) * FRAME_BYTES


def pack_layer_q(proj, raw, dims):
    check_dims(dims)
    data = np.asarray(proj)
    if data.dtype != np.uint8 or data.ndim != 1 or data.size < 2 * sum(w.size for w in dims.weights.values()):
        raise ValueError('Expected the complete layer projection byte blob')
    records = np.frombuffer(raw, np.uint8)
    if records.size != N * (K // COLS) * 66:
        raise ValueError('IQ2 Q tensor size mismatch')
    records = records.reshape(N, K // COLS, 66)
    out = data.copy()
    for rb in range(N // ROWS):
        for kb in range(K // COLS):
            off = frame_offset(rb, kb)
            frame = out[off:off + FRAME_BYTES]
            frame[:] = 0
            frame[:HEADER.size] = np.frombuffer(HEADER.pack(MAGIC, 1, 16, ROWS, COLS, kb, K // COLS), np.uint8)
            frame[HEADER.size:HEADER.size + ROWS * 66] = records[rb * ROWS:(rb + 1) * ROWS, kb].reshape(-1)
    return out


def unpack_layer_q(proj, dims):
    check_dims(dims)
    data = np.ascontiguousarray(proj).view(np.uint8).reshape(-1)
    if data.size < N // ROWS * (K // COLS) * FRAME_BYTES:
        raise ValueError('Truncated framed Q')
    raw = np.empty((N, K // COLS, 66), np.uint8)
    for rb in range(N // ROWS):
        for kb in range(K // COLS):
            off = frame_offset(rb, kb)
            frame = data[off:off + FRAME_BYTES]
            if HEADER.unpack_from(frame) != (MAGIC, 1, 16, ROWS, COLS, kb, K // COLS):
                raise ValueError('IQ2 Q frame header/shape/column mismatch')
            if np.any(frame[HEADER.size + ROWS * 66:]):
                raise ValueError('Nonzero IQ2 Q transport padding')
            raw[rb * ROWS:(rb + 1) * ROWS, kb] = frame[HEADER.size:HEADER.size + ROWS * 66].reshape(ROWS, 66)
    return raw.tobytes()


def is_iq2_frame(data, offset=0):
    raw = np.asarray(data).view(np.uint8).reshape(-1)
    return raw[offset:offset + len(MAGIC)].tobytes() == MAGIC
