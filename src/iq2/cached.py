"""Bounded A residency on one MemTile, without a host activation permutation."""

from .batched import batched_taps, batched_traffic, validate_batched


def validate_cached(m, k, n, rows=256, mode='full'):
    validate_batched(m, k, n, rows, mode)
    if m * k * 2 > 512 * 1024:
        raise ValueError('Activation cache exceeds the explicit 512 KiB single-MemTile budget')
    if n // 64 > 63:
        raise ValueError('Replay count exceeds the 6-bit lock credit budget')


def cached_taps(m, k, n, lane, rows=256):
    from aie.helpers.taplib import TensorAccessPattern
    validate_cached(m, k, n, rows)
    _, q, c = batched_taps(m, k, n, lane, rows)
    a = TensorAccessPattern((m, k), 0, sizes=(m * k,), strides=(1,))
    return a, q, c


def cache_replay_tap(m, k, n, rows=256):
    from aie.helpers.taplib import TensorAccessPattern
    validate_cached(m, k, n, rows)
    return TensorAccessPattern((m, k), 0, sizes=(n // 64, k // 32, rows, 32),
                               strides=(0, 32, k, 1))


def fill_parts(m, k):
    """Split at 256 KiB, below the MemTile BD's 131071-word length cap."""
    from aie.helpers.taplib import TensorAccessPattern
    count, chunk = m * k, 128 * 1024
    return [TensorAccessPattern((m, k), offset, sizes=(min(chunk, count - offset),), strides=(1,))
            for offset in range(0, count, chunk)]


def replay_parts(m, k):
    """One K32-ordered pass over A, split into <=256 KiB descriptors."""
    from aie.helpers.taplib import TensorAccessPattern
    slices = (128 * 1024) // (m * 32)
    return [TensorAccessPattern((m, k), offset, sizes=(min(slices, (k - offset) // 32), m, 32),
                                strides=(32, k, 1)) for offset in range(0, k, slices * 32)]


def cached_traffic(m, k, n, rows=256):
    validate_cached(m, k, n, rows)
    result = batched_traffic(m, k, n, rows)
    result['activation_reads'] = m * k * 2
    result['activation_cache_bytes'] = m * k * 2
    result['activation_memtile_stream_bytes'] = m * k * 2 * (n // 64)
    return result
