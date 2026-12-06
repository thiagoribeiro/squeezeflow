"""Projection geometry and byte-only permutation of already encoded BFP blocks."""

import numpy as np

K_TILE, N_TILE, CT_K = 256, 64, 16


def check_shape(k, n, k_tile=K_TILE, n_tile=N_TILE, ct_k=CT_K):
    if (any(not isinstance(v, int) or v <= 0 for v in (k, n, k_tile, n_tile, ct_k))
            or k % k_tile or n % n_tile or k_tile % ct_k or ct_k % 8 or n_tile % 8):
        raise ValueError('Projection shape must tile exactly in K/N with eight-value BFP groups')


def reorder_bfp(linear, k, n, *, k_tile=K_TILE, n_tile=N_TILE, ct_k=CT_K, inverse=False):
    """Permute opaque nine-byte blocks: (N,K) rows <-> SDK packed B.

    No floating point conversion, requantization or exponent changes here.
    The final SDK axes are (cb,kb,kslice,tb,k8,n8,byte), where each byte
    group stores eight consecutive K values for one N.
    """
    check_shape(k, n, k_tile, n_tile, ct_k)
    data = np.asarray(linear)
    if data.dtype != np.uint8 or data.size != n * k // 8 * 9:
        raise ValueError('Expected exactly N*K/8 nine-byte BFP blocks as uint8')
    row_shape = (n // n_tile, n_tile // 8, 8, k // k_tile, k_tile // ct_k, ct_k // 8, 9)
    axes = (0, 3, 4, 1, 5, 2, 6)
    if inverse:
        packed_shape = tuple(row_shape[i] for i in axes)
        view = data.reshape(packed_shape).transpose(tuple(np.argsort(axes)))
    else:
        view = data.reshape(row_shape).transpose(axes)
    return np.ascontiguousarray(view).reshape(-1)


def projection_gemm(m, k, n):
    """Pinned FastFlowLM arithmetic, no activation, pre-packed BFP16 B."""
    from iron.operators.flm import ProjectionGEMM
    check_shape(k, n)
    return ProjectionGEMM(M=m, K=k, N=n, tile_n=N_TILE, k_tile=K_TILE, ct_k=CT_K,
                          epilogue='none', epilogue_modes=('none',), precision='medium',
                          bfp16_b=True, rounding='floor')
