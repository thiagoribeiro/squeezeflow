"""Private compressed block ordering and bounded native projection geometry."""

import numpy as np

M_TILE, N_TILE, K_BLOCK, A_SLICE = 64, 8, 256, 32
Q_BYTES = N_TILE * 66
LAYOUT = 'n8k256-ggml66-v1'


def validate_shape(m, k, n, lanes):
    if (any(not isinstance(v, int) or v <= 0 for v in (m, k, n, lanes))
            or m % M_TILE or k % K_BLOCK or n % (N_TILE * lanes)
            or lanes not in (1, 2, 4, 8)):
        raise ValueError('Expected M%64=0, K%256=0, N%(8*lanes)=0 and lanes in 1,2,4,8')


def pack_iq2_tiles(raw, k, n, *, inverse=False):
    """Losslessly permute 66-byte blocks to (n8_tile,k256,n8,bytes).

    An initial weight-cache step, not an inference-time BFP permutation.
    No signs, codebook indices, scales, padding or payload size are changed.
    """
    validate_shape(64, k, n, 1)
    data = np.frombuffer(raw, np.uint8) if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw)
    if data.dtype != np.uint8 or data.size != n * (k // 256) * 66:
        raise ValueError('IQ2 matrix byte length/type does not match N,K')
    if inverse:
        values = data.reshape(n // 8, k // 256, 8, 66).transpose(0, 2, 1, 3)
    else:
        values = data.reshape(n // 8, 8, k // 256, 66).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(values).reshape(-1)


def input_taps(m, k, n, n8_tile, m_tile):
    """Actual SDK transfer descriptors in element units, independently testable."""
    from aie.helpers.taplib import TensorAccessPattern
    validate_shape(m, k, n, 1)
    if not 0 <= n8_tile < n // 8 or not 0 <= m_tile < m // 64:
        raise ValueError('Projection tile index out of range')
    a = TensorAccessPattern((m, k), offset=m_tile * 64 * k,
                           sizes=(k // 256, 8, 64, 32), strides=(256, 32, k, 1))
    q = TensorAccessPattern((n * (k // 256) * 66,), offset=n8_tile * (k // 256) * Q_BYTES,
                           sizes=(k // 256 * Q_BYTES,), strides=(1,))
    c = TensorAccessPattern((m, n), offset=m_tile * 64 * n + n8_tile * 8,
                           sizes=(64, 8), strides=(n, 1))
    return a, q, c


def traffic_bytes(m, k, n, lanes):
    """Payload moved by the declared DMA schedule, excluding runtime metadata."""
    validate_shape(m, k, n, lanes)
    return {'activation_reads': m * k * 2 * (n // (8 * lanes)),
            'IQ2_reads': n * (k // 256) * 66 * (m // 64),
            'output_writes': m * n * 2, 'expanded_weight_DDR': 0}
