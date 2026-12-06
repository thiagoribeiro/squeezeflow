"""P7: GGUF blocks for FastFlowLM's fused Gemma 4 decode layer (see iq2p.h).

transcode() turns 32 GGUF rows of one 256-column super-block into one
5120-byte block, keeping every scale and code; decode() gives back the
represented weights (float64, exact) for the lossless check against GGML;
matvec() reproduces the kernel's arithmetic bit for bit (fp32 adds with
round-to-nearest-even, bf16 narrowing toward minus infinity).
"""
import numpy as np

from aie.utils.aie2p_emulation import round_bf16

from iq2.reference import codebooks

BLOCK, TAG, A_OFF, B_OFF, D_OFF = 5120, 5116, 4096, 4352, 4608
ROWS, COLS = 32, 256
GGUF_BYTES = {16: 66, 10: 84, 12: 144}
KMASK = np.array([1, 2, 4, 8, 16, 32, 64, 128], np.uint8)


def f16(raw):
    return np.ascontiguousarray(raw).view('<f2').astype(np.float64)[..., 0]


def bf16_floor(x):
    """bf16 toward minus infinity (a core's default narrowing), as float64."""
    return np.asarray(round_bf16(np.asarray(x, np.float64)), np.float64)


def _bf16_floor_unused(x):
    """float64 values (fp32-representable) narrowed to bf16 toward minus infinity."""
    f = np.asarray(x, np.float32)
    bits = f.view(np.uint32)
    neg = (bits >> 31).astype(bool)
    low = bits & 0xFFFF
    hi = bits & 0xFFFF0000
    # toward minus infinity: positive values truncate; negative values with a
    # nonzero tail move one bf16 step away from zero
    up = neg & (low != 0)
    hi = np.where(up, hi + 0x10000, hi).astype(np.uint32)
    return hi.view(np.float32).astype(np.float64)


def split_bf16(value):
    """hi + lo == value exactly, both bf16 (value: fp16 or a <=16-bit product)."""
    v = np.asarray(value, np.float64)
    hi = bf16_floor(v)
    lo = v - hi
    if not np.array_equal(bf16_floor(lo), lo):
        raise ValueError('scale needs more than two bf16 pieces')
    return hi, lo


def bf16_bits(x):
    return (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _pack_planes(bits):
    """bits[..., t, r] (r = 32 rows) -> uint32 words[..., t] with bit r = row r."""
    weights = (np.uint64(1) << np.arange(32, dtype=np.uint64))
    return (bits.astype(np.uint64) * weights).sum(-1).astype(np.uint32)


def _iq2_fields(raw):
    """raw[n, 66] -> d[n], magnitudes/negatives [n, 256], ls[n, 8]."""
    grid, signs = codebooks()
    d = f16(raw[:, :2])
    groups = raw[:, 2:].reshape(-1, 8, 8)
    meta = groups[:, :, 4:].copy().view('<u4')[..., 0]
    idx = groups[:, :, :4]
    mags = grid[idx].reshape(-1, 256)
    sel = ((meta[:, :, None] >> (7 * np.arange(4, dtype=np.uint32))) & 127).astype(np.uint8)
    sb = signs[sel]  # [n, 8, 4]
    neg = (sb[..., None] & KMASK) != 0  # [n, 8, 4, 8]
    return d, mags, neg.reshape(-1, 256), (meta >> 28).astype(np.uint8)


def _q4k_fields(raw):
    d, dmin = f16(raw[:, 0:2]), f16(raw[:, 2:4])
    sc_raw, qs = raw[:, 4:16].astype(np.uint16), raw[:, 16:144]
    sc = np.zeros((raw.shape[0], 8), np.uint8); mn = np.zeros_like(sc)
    for j in range(8):
        if j < 4:
            sc[:, j] = sc_raw[:, j] & 63; mn[:, j] = sc_raw[:, j + 4] & 63
        else:
            sc[:, j] = (sc_raw[:, j + 4] & 0xF) | ((sc_raw[:, j - 4] >> 6) << 4)
            mn[:, j] = (sc_raw[:, j + 4] >> 4) | ((sc_raw[:, j] >> 6) << 4)
    q = np.zeros((raw.shape[0], 256), np.uint8)
    for j in range(4):
        chunk = qs[:, 32 * j:32 * j + 32]
        q[:, 64 * j:64 * j + 32] = chunk & 0xF
        q[:, 64 * j + 32:64 * j + 64] = chunk >> 4
    return d, dmin, sc, mn, q


def _q2k_fields(raw):
    scales, qs = raw[:, :16], raw[:, 16:80]
    d, dmin = f16(raw[:, 80:82]), f16(raw[:, 82:84])
    q = np.zeros((raw.shape[0], 256), np.uint8)
    for h in range(2):
        qh = qs[:, 32 * h:32 * h + 32]
        for j in range(4):
            base = 128 * h + 32 * j
            q[:, base:base + 16] = (qh[:, :16] >> (2 * j)) & 3
            q[:, base + 16:base + 32] = (qh[:, 16:] >> (2 * j)) & 3
    return d, dmin, scales & 0xF, scales >> 4, q


def transcode(kind, raw):
    """raw[nb, 32, bytes]: nb blocks of 32 rows, one super-block each -> uint8[nb, 5120]."""
    raw = np.ascontiguousarray(raw, np.uint8)
    nb = raw.shape[0]
    flat = raw.reshape(nb * ROWS, GGUF_BYTES[kind])
    out = np.zeros((nb, BLOCK), np.uint8)
    if kind == 16:
        d, mags, neg, ls = _iq2_fields(flat)
        mags = mags.reshape(nb, ROWS, 8, 32).transpose(0, 2, 3, 1)  # [nb, j, t, r]
        neg = neg.reshape(nb, ROWS, 8, 32).transpose(0, 2, 3, 1)
        if not np.all(np.isin(mags, (8, 25, 43))):
            raise ValueError('IQ2_XXS grid value outside {8, 25, 43}')
        planes = np.stack([_pack_planes(mags == 8), _pack_planes(mags == 25), _pack_planes(neg)], 2)  # [nb, j, 3, t]
        out[:, :3072] = planes.reshape(nb, -1).view(np.uint8).reshape(nb, 3072)
        a = (2 * ls.astype(np.int32) + 1).astype(np.uint8).reshape(nb, ROWS, 8).transpose(0, 2, 1)
        out[:, A_OFF:A_OFF + 256] = a.reshape(nb, 256)
        D = d / 8
        M = np.zeros_like(D)
    else:
        if kind == 12:
            d, dmin, a, b, q = _q4k_fields(flat)
            a = a.reshape(nb, ROWS, 8).transpose(0, 2, 1)
            b = b.reshape(nb, ROWS, 8).transpose(0, 2, 1)
            out[:, A_OFF:A_OFF + 256] = a.reshape(nb, 256)
            out[:, B_OFF:B_OFF + 256] = b.reshape(nb, 256)
        elif kind == 10:
            d, dmin, a, b, q = _q2k_fields(flat)
            ab = (a | (b << 4)).reshape(nb, ROWS, 16).transpose(0, 2, 1)
            out[:, A_OFF:A_OFF + 512] = ab.reshape(nb, 512)
        else:
            raise ValueError('unsupported GGUF type %d' % kind)
        codes = q.reshape(nb, ROWS, 256).transpose(0, 2, 1).reshape(nb, 256 * 32)  # element col*32 + r
        out[:, :4096] = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
        D, M = d, -dmin
    dh, dl = split_bf16(D.reshape(nb, ROWS))
    mh, ml = split_bf16(M.reshape(nb, ROWS))
    scales = np.concatenate([dh, dl, mh, ml], 1)
    out[:, D_OFF:D_OFF + 256] = bf16_bits(scales).view(np.uint8).reshape(nb, 256)
    out[:, TAG:TAG + 4] = np.frombuffer(np.uint32(kind).tobytes(), np.uint8)
    return out


def fields(blocks):
    """uint8[nb, 5120] -> dict of decoded block fields (float64 / int arrays, lanes last)."""
    blocks = np.ascontiguousarray(blocks, np.uint8)
    nb = blocks.shape[0]
    kinds = blocks[:, TAG:TAG + 4].copy().view('<u4')[:, 0]
    if np.unique(kinds).size != 1:
        raise ValueError('mixed block kinds')
    kind = int(kinds[0])
    sc = blocks[:, D_OFF:D_OFF + 256].copy().view('<u2').astype(np.uint32) << 16
    sc = sc.view(np.float32).astype(np.float64).reshape(nb, 4, 32)
    f = dict(kind=kind, Dh=sc[:, 0], Dl=sc[:, 1], Mh=sc[:, 2], Ml=sc[:, 3])
    if kind == 16:
        words = blocks[:, :3072].copy().view('<u4').reshape(nb, 8, 3, 32)
        bit = lambda w: ((w[..., None] >> np.arange(32, dtype=np.uint32)) & 1).astype(bool)  # [nb, j, t, r]
        m8, m25, sg = bit(words[:, :, 0]), bit(words[:, :, 1]), bit(words[:, :, 2])
        mag = np.where(m8, 8, np.where(m25, 25, 43))
        f['code'] = np.where(sg, -mag, mag).astype(np.float64)  # [nb, j, t, r]
        f['a'] = blocks[:, A_OFF:A_OFF + 256].reshape(nb, 8, 32).astype(np.float64)
    else:
        packed = blocks[:, :4096]
        codes = np.empty((nb, 8192), np.uint8)
        codes[:, 0::2] = packed & 0xF; codes[:, 1::2] = packed >> 4
        codes = codes.reshape(nb, 256, 32).astype(np.float64)  # [nb, col, r]
        if kind == 12:
            f['code'] = codes.reshape(nb, 8, 32, 32)
            f['a'] = blocks[:, A_OFF:A_OFF + 256].reshape(nb, 8, 32).astype(np.float64)
            f['b'] = blocks[:, B_OFF:B_OFF + 256].reshape(nb, 8, 32).astype(np.float64)
        else:
            f['code'] = codes.reshape(nb, 16, 16, 32)
            ab = blocks[:, A_OFF:A_OFF + 512].reshape(nb, 16, 32)
            f['a'] = (ab & 0xF).astype(np.float64); f['b'] = (ab >> 4).astype(np.float64)
    return f


def decode(blocks):
    """Represented weights, float64 [nb, 32 rows, 256 cols] (exact)."""
    f = fields(blocks)
    D = f['Dh'] + f['Dl']; M = f['Mh'] + f['Ml']
    nb = D.shape[0]
    code, a = f['code'], f['a']  # [nb, g, t, r], [nb, g, r]
    w = D[:, None, None, :] * a[:, :, None, :] * code
    if f['kind'] != 16:
        w = w + M[:, None, None, :] * f['b'][:, :, None, :]
    return w.reshape(nb, 256, 32).transpose(0, 2, 1)


def _f32(x):
    return np.asarray(x, np.float64).astype(np.float32).astype(np.float64)


def block_terms(blocks, x):
    """Per-block (U, V) and scale pieces for activations x[nb, 256] (bf16 values)."""
    f = fields(blocks)
    code = f['code']
    nb, G, n, _ = code.shape
    xg = np.asarray(x, np.float64).reshape(nb, G, n)
    U = np.zeros((nb, 32)); V = np.zeros((nb, 32))
    for g in range(G):
        T = code[:, g, 0, :] * xg[:, g, 0, None]
        S = np.broadcast_to(xg[:, g, 0, None], (nb, 32)).copy()
        for t in range(1, n):
            T = _f32(T + code[:, g, t, :] * xg[:, g, t, None])
            S = _f32(S + xg[:, g, t, None])
        th = bf16_floor(T); tl = bf16_floor(T - th)
        a = f['a'][:, g, :]
        U = _f32(U + th * a); U = _f32(U + tl * a)
        if f['kind'] != 16:
            sh = bf16_floor(S); sl = bf16_floor(S - sh)
            b = f['b'][:, g, :]
            V = _f32(V + sh * b); V = _f32(V + sl * b)
    return f, U, V


def accumulate(blocks, x, c):
    """c[nb, 32] (fp32) after one proj_accumulate per block, as the kernel does it."""
    blocks = np.ascontiguousarray(blocks, np.uint8)
    kinds = blocks[:, TAG:TAG + 4].copy().view('<u4')[:, 0]
    if np.unique(kinds).size > 1:
        out = np.asarray(c, np.float64).copy()
        x = np.asarray(x, np.float64)
        for k in np.unique(kinds):
            sel = kinds == k
            out[sel] = _accumulate(blocks[sel], x[sel], out[sel])
        return out
    return _accumulate(blocks, x, c)


def _accumulate(blocks, x, c):
    f, U, V = block_terms(blocks, x)
    c = np.asarray(c, np.float64).copy()

    def fin(c, X, H, L):
        xh = bf16_floor(X); xl = bf16_floor(X - xh)
        for p, q in ((xh, H), (xh, L), (xl, H), (xl, L)):
            c = _f32(c + p * q)
        return c
    c = fin(c, U, f['Dh'], f['Dl'])
    if f['kind'] != 16:
        c = fin(c, V, f['Mh'], f['Ml'])
    return c


def matvec(grid_blocks, x):
    """grid_blocks[nb_r, nb_c, 5120] (natural block grid of one weight), x[cols] -> fp32 y[rows].

    Column blocks accumulate in ascending order into a zeroed fp32 accumulator.
    """
    nb_r, nb_c = grid_blocks.shape[:2]
    x = np.asarray(x, np.float64).reshape(nb_c, 256)
    c = np.zeros((nb_r, 32))
    for j in range(nb_c):
        c = accumulate(grid_blocks[:, j], np.broadcast_to(x[j], (nb_r, 256)), c)
    return c.reshape(-1)


def tensor_blocks(kind, raw, rows, cols):
    """GGUF tensor bytes (rows x cols, row-major super-blocks) -> natural block grid [rows/32, cols/256, 5120]."""
    per = GGUF_BYTES[kind]
    data = np.frombuffer(raw, np.uint8).reshape(rows // 32, 32, cols // 256, per).transpose(0, 2, 1, 3)
    nb_r, nb_c = rows // 32, cols // 256
    return transcode(kind, data.reshape(nb_r * nb_c, 32, per)).reshape(nb_r, nb_c, BLOCK)


def q4nx_order(grid):
    """Natural block grid -> bytes in the layer's order: band pairs, column block, band."""
    nb_r, nb_c = grid.shape[:2]
    if nb_r % 2:
        raise ValueError('row bands must pair up')
    return np.ascontiguousarray(grid.reshape(nb_r // 2, 2, nb_c, BLOCK).transpose(0, 2, 1, 3)).reshape(-1)


def bf16_blocked_order(grid):
    """Natural block grid -> 16384-byte bf16 blocks (row-block major), IQ2P bytes first."""
    nb_r, nb_c = grid.shape[:2]
    out = np.zeros((nb_r, nb_c, 16384), np.uint8)
    out[:, :, :BLOCK] = grid
    return out.reshape(-1)
