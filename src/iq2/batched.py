"""One streaming DMA task per operand/lane for a single M work tile."""

from .tiled import validate_tiled, tiled_traffic


def validate_batched(m, k, n, rows=256, mode='full'):
    validate_tiled(m, k, n, rows, mode)
    if m != rows:
        raise ValueError('The streaming schedule currently requires exactly one M work tile')


def batched_taps(m, k, n, lane, rows=256):
    from aie.helpers.taplib import TensorAccessPattern
    validate_batched(m, k, n, rows)
    if not isinstance(lane, int) or not 0 <= lane < 8:
        raise ValueError('Expected lane index in 0..7')
    rounds, packet = n // 64, (k // 256) * 528
    # K256 and its eight K32 slices merge into one K/32 dimension. That
    # leaves the fourth DMA dimension free to repeat A over all N rounds.
    a = TensorAccessPattern((m, k), offset=0, sizes=(rounds, k // 32, rows, 32),
                           strides=(0, 32, k, 1))
    q = TensorAccessPattern((n * (k // 256) * 66,), offset=lane * packet,
                           sizes=(rounds, packet), strides=(8 * packet, 1))
    c = TensorAccessPattern((m, n), offset=lane * 8,
                           sizes=(rounds, rows, 8), strides=(64, n, 1))
    return a, q, c


def batched_traffic(m, k, n, rows=256):
    validate_batched(m, k, n, rows)
    result = tiled_traffic(m, k, n, rows)
    result['synchronized_task_groups'] = 1
    return result
