"""Geometry of the larger-M experiment; the validated M64 path stays fixed."""

from .fused import Q_BYTES, validate_shape

MODES = ('full', 'transfer', 'decode_pack', 'mac_only')


def validate_tiled(m, k, n, rows, mode='full'):
    validate_shape(m, k, n, 8)
    if rows not in (64, 128, 256) or m % rows or mode not in MODES:
        raise ValueError('Expected rows in 64,128,256 dividing M and a known diagnostic mode')


def tiled_taps(m, k, n, n8_tile, m_tile, rows):
    from aie.helpers.taplib import TensorAccessPattern
    validate_tiled(m, k, n, rows)
    if not 0 <= n8_tile < n // 8 or not 0 <= m_tile < m // rows:
        raise ValueError('Projection tile index out of range')
    a = TensorAccessPattern((m, k), offset=m_tile * rows * k,
                           sizes=(k // 256, 8, rows, 32), strides=(256, 32, k, 1))
    q = TensorAccessPattern((n * (k // 256) * 66,), offset=n8_tile * (k // 256) * Q_BYTES,
                           sizes=(k // 256 * Q_BYTES,), strides=(1,))
    c = TensorAccessPattern((m, n), offset=m_tile * rows * n + n8_tile * 8,
                           sizes=(rows, 8), strides=(n, 1))
    return a, q, c


def tiled_traffic(m, k, n, rows):
    validate_tiled(m, k, n, rows)
    return {'activation_reads': m * k * 2 * (n // 64),
            'IQ2_reads': n * (k // 256) * 66 * (m // rows),
            'output_writes': m * n * 2, 'expanded_weight_DDR': 0,
            'synchronized_task_groups': (n // 64) * (m // rows),
            'IQ2_decoded_weights_full_mode': n * k * (m // rows)}


def expected_local_bytes(rows):
    """Declared FIFO/scratch/data payload, excluding code, stack and gaps."""
    if rows not in (64, 128, 256):
        raise ValueError('Unknown tile size')
    # A depth 2 + C depth 2 + f32 state; Q, BF16/BFP W, data reserve.
    return rows * (128 + 32 + 32) + 2 * 528 + 4096 + 2304 + 4096
