"""Pinned whole-layer CPU reference with only tagged IQ2 Q multiplication replaced."""

import types
from functools import lru_cache
import numpy as np
from ml_dtypes import bfloat16
from iron.operators.flm.layer import reference as sdk
from iron.operators.flm.layer.design import LayerDims, LayerType
from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE

from .gemv import gemv_reference
from .layer_frames import is_iq2_frame, unpack_layer_q, pack_layer_q
from .oracle import Oracle
from .reference import bf16_bits


class _IQ2:
    def __init__(self, weights):
        self.weights = weights


@lru_cache(maxsize=1)
def _oracle():
    return Oracle()


def _parse(proj, offset, rows, cols):
    if not is_iq2_frame(proj, offset):
        return sdk.parse_q4nx(proj, offset, rows, cols)
    if (offset, rows, cols) != (0, 2048, 1536):
        raise ValueError('IQ2 frame outside the audited layer-0 SWA Q projection')
    dims = LayerDims(FLM_GEMMA4_E2B_DECODE, LayerType.SWA)
    raw = unpack_layer_q(proj, dims)
    w = bf16_bits(_oracle()(raw)).view(bfloat16).reshape(rows, cols)
    return _IQ2(w), None, None


def _matvec(x, codes, scales, mins):
    if isinstance(codes, _IQ2):
        return gemv_reference(np.asarray(x).astype(bfloat16), codes.weights).astype(np.float64)
    return sdk.q4_matvec(x, codes, scales, mins)


def _clone(fn):
    # Function globals are copied, never patched on the installed SDK module.
    namespace = dict(vars(sdk), parse_q4nx=_parse, q4_matvec=_matvec)
    return types.FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)


reference = _clone(sdk.reference)
query = _clone(sdk._query)


def inputs(dims, context_len, max_l, raw, seed):
    """Synthetic remainder of a layer, real or synthetic IQ2 Q explicitly supplied."""
    x, original, rms, rr, kv = sdk.generate_inputs(dims, context_len, max_l, seed=seed)
    mixed = pack_layer_q(original, raw, dims)
    # Replant attention needles using IQ2 Q, not the displaced Q4NX query.
    rng = np.random.default_rng(seed + 10000)
    rows, dk = dims.kv_rows(max_l), dims.dk
    cache = np.zeros((2, rows, dk), np.float64)
    valid = min(context_len, rows)
    cache[0, :valid] = rng.normal(0, 0.1, (valid, dk))
    cache[1, :valid] = rng.normal(0, 1, (valid, dk))
    q = query(dims, sdk.proj_layout(dims), x, mixed, rms, rr, sdk.rope_rms_layout(dims))
    sdk._plant_needles(dims, context_len, cache, q, rng)
    kv = sdk.to_bf16(cache.reshape(-1), 'conv_even')
    return (x, mixed, rms, rr, kv), original
