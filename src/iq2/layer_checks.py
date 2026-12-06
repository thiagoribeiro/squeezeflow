"""Unchanged numerical gates from the pinned official whole-layer test."""

import hashlib
import numpy as np
from ml_dtypes import bfloat16
from .sources import ROOT

TEST = ROOT / 'artifacts/upstream-sources/IRON/iron/operators/flm/layer/test.py'
TEST_BLOB = '120d6779f1fb59e565dbc86b5c46414cd3d039b7'
RTOL_X, RTOL_KV = 1e-2, 2e-3


def official_limits():
    data = TEST.read_bytes()
    if hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() != TEST_BLOB:
        raise ValueError('Official layer test does not match the pinned Git blob')
    if b'RTOL_X = 1e-2' not in data or b'RTOL_KV = 2e-3' not in data:
        raise ValueError('Official layer limits changed')
    return {'relative_L2_x': RTOL_X, 'relative_L2_new_kv_rows': RTOL_KV,
            'source': str(TEST.relative_to(ROOT)), 'git_blob': TEST_BLOB,
            'commit': 'b7e8ea91eaad163c01fbc93e9253eb66163d4fce'}


def check_outputs(dims, context_len, max_l, got_x, got_kv, want_x, want_kv):
    official_limits()
    def as_bits(value):
        return np.ascontiguousarray(value).reshape(-1).view(np.uint16)
    gx, gkv, wx, wkv = map(as_bits, (got_x, got_kv, want_x, want_kv))
    if gx.shape != wx.shape or gkv.shape != wkv.shape:
        raise AssertionError('Output shape mismatch')
    D, dk = dims.geometry.model_dim, dims.dk
    def rel(got, want):
        a, b = (x.view(bfloat16).astype(np.float64) for x in (got, want))
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise AssertionError('Nonfinite layer output/reference')
        return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
    errors = {'x': rel(gx[:D], wx[:D])}
    np.testing.assert_array_equal(gx[D:], wx[D:], err_msg='Layer wrote x past D')
    untouched = np.ones(wkv.size, bool)
    if not dims.skip:
        row = dims.kv_row(context_len)
        v_off = dims.kv_rows(max_l) * dk
        for name, offset in (('k', row * dk), ('v', v_off + row * dk)):
            sl = slice(offset, offset + dk)
            errors[name] = rel(gkv[sl], wkv[sl])
            untouched[sl] = False
    np.testing.assert_array_equal(gkv[untouched], wkv[untouched], err_msg='Layer wrote other KV rows')
    if any(value > (RTOL_X if name == 'x' else RTOL_KV) for name, value in errors.items()):
        raise AssertionError('Official relative L2 gate failed: ' + str(errors))
    return errors
