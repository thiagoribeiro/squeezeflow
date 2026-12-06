"""Single-token geometry, DMA descriptors and an independent BF16 dot model."""

import numpy as np
from ml_dtypes import bfloat16


def validate_gemv(k, n):
    if (any(type(v) is not int or v <= 0 for v in (k, n))
            or k % 256 or n % 64):
        raise ValueError('Expected K%256=0 and N%64=0 on eight cores')


def gemv_taps(k, n, lane, *, control=False, stride=66):
    from aie.helpers.taplib import TensorAccessPattern
    validate_gemv(k, n)
    if stride not in (66, 68):
        raise ValueError('Expected a 66- or 68-byte IQ2 record')
    if type(lane) is not int or not 0 <= lane < 8:
        raise ValueError('Expected lane in 0..7')
    rounds = n // 64
    a = TensorAccessPattern((k,), offset=0, sizes=(1 if control else rounds, k), strides=(0, 1))
    if control:
        w = TensorAccessPattern((n, k), offset=lane * 8 * k,
                               sizes=(rounds, 8 * k), strides=(64 * k, 1))
    else:
        packet = (k // 256) * (8 * stride)
        w = TensorAccessPattern((n * (k // 256) * stride,), offset=lane * packet,
                               sizes=(rounds, packet), strides=(8 * packet, 1))
    c = TensorAccessPattern((n,), offset=lane * 8, sizes=(rounds, 8), strides=(64, 1))
    return a, w, c


def gemv_traffic(k, n, *, stride=66):
    validate_gemv(k, n)
    if stride not in (66, 68):
        raise ValueError('Expected a 66- or 68-byte IQ2 record')
    return {'activation_reads': 2 * k * (n // 64), 'IQ2_reads': n * (k // 256) * stride,
            'output_writes': 2 * n, 'expanded_weight_DDR': 0, 'synchronized_task_groups': 1}


def gemv_reference(a, w):
    """64 FP32 lanes per output, followed by halving reduction and BF16/RNE.

    Each BF16 product is exact in FP32; float64 followed by FP32 models
    accumulation without first rounding a product. This is a host model,
    not a claim that AIE FP32 arithmetic is fully emulated.
    """
    a, w = np.asarray(a), np.asarray(w)
    if a.dtype != bfloat16 or w.dtype != bfloat16 or a.ndim != 1 or w.ndim != 2 or w.shape[1] != a.size:
        raise ValueError('Expected BF16 A[K] and W[N,K]')
    validate_gemv(a.size, w.shape[0])
    acc = np.zeros((w.shape[0], 64), np.float32)
    for k0 in range(0, a.size, 64):
        acc = (acc.astype(np.float64) + w[:, k0:k0 + 64].astype(np.float64)
               * a[k0:k0 + 64].astype(np.float64)).astype(np.float32)
    for half in (32, 16, 8, 4, 2, 1):
        acc = (acc[:, :half].astype(np.float64) + acc[:, half:2 * half].astype(np.float64)).astype(np.float32)
    return acc[:, 0].astype(bfloat16)


def expected_gemv_local_bytes(stride=66):
    # Double-buffered A256, IQ2 n8/K256 and C8, plus W8x256, acc8x64 and reserve.
    if stride not in (66, 68):
        raise ValueError('Expected a 66- or 68-byte IQ2 record')
    return 2 * (256 * 2 + 8 * stride + 8 * 2) + 8 * 256 * 2 + 8 * 64 * 4 + 4096
