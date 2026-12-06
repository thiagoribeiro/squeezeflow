"""P7.1: compact IQ2P blocks (iq2p.h) <-> the 5120-byte working form of pack.py.

pack.py transcodes GGUF super-blocks into 5120-byte blocks and models the
kernel's arithmetic on them. The layer streams compact blocks: BLOCK bytes,
or two BLOCK-byte objects for qkv. The conversion only moves bits; expand()
inverts compact() exactly, so pack's reference applies unchanged.
"""
import numpy as np

from flm_iq2 import pack

BLOCK = 3584
TAG = 3580
IQ2_A, IQ2_D = 3072, 3328
Q2K_AB, Q2K_D = 2048, 2560
Q4K_SPLIT, Q4K_A, Q4K_B, Q4K_D = 3584, 512, 768, 1024


def _kinds(blocks):
    return blocks[:, pack.TAG:pack.TAG + 4].copy().view('<u4')[:, 0]


def _tag(kind):
    return np.frombuffer(np.uint32(kind).tobytes(), np.uint8)


def _q2_pack(nibbles):
    """uint4 codes (element col*32 + r, two per byte) -> bit planes [nb, 2048].

    Per 16-column group g (128 bytes): lo[16], hi[16] uint32, word t = column
    16g + t, bit r = row r; code = lo + 2 * hi.
    """
    nb = nibbles.shape[0]
    codes = np.empty((nb, 8192), np.uint8)
    codes[:, 0::2] = nibbles & 0xF; codes[:, 1::2] = nibbles >> 4
    if codes.max(initial=0) > 3:
        raise ValueError('Q2_K code above 3')
    c = codes.reshape(nb, 16, 16, 32)  # [nb, g, t, r]
    planes = np.stack([pack._pack_planes((c & 1).astype(bool)), pack._pack_planes((c >> 1).astype(bool))], 2)  # [nb, g, 2, t]
    return np.ascontiguousarray(planes).view(np.uint8).reshape(nb, 2048)


def _q2_unpack(planes):
    nb = planes.shape[0]
    w = np.ascontiguousarray(planes).view('<u4').reshape(nb, 16, 2, 16)
    bit = lambda x: (x[..., None] >> np.arange(32, dtype=np.uint32)) & 1  # [nb, g, t, r]
    c = (bit(w[:, :, 0]) + 2 * bit(w[:, :, 1])).astype(np.uint8).reshape(nb, 8192)
    return (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8)


def _single(blocks, kinds):
    nb = blocks.shape[0]
    out = np.zeros((nb, BLOCK), np.uint8)
    iq2, q2k = kinds == 16, kinds == 10
    if np.any(~(iq2 | q2k)):
        raise ValueError('only IQ2_XXS and Q2_K fit one compact object')
    b = blocks[iq2]
    out[iq2, :3072] = b[:, :3072]
    out[iq2, IQ2_A:IQ2_A + 256] = b[:, pack.A_OFF:pack.A_OFF + 256]
    out[iq2, IQ2_D:IQ2_D + 128] = b[:, pack.D_OFF:pack.D_OFF + 128]
    if np.any(b[:, pack.D_OFF + 128:pack.D_OFF + 256]):
        raise ValueError('IQ2_XXS block with a nonzero M')
    b = blocks[q2k]
    out[q2k, :2048] = _q2_pack(b[:, :4096])
    out[q2k, Q2K_AB:Q2K_AB + 512] = b[:, pack.A_OFF:pack.A_OFF + 512]
    out[q2k, Q2K_D:Q2K_D + 256] = b[:, pack.D_OFF:pack.D_OFF + 256]
    out[:, TAG:TAG + 4] = blocks[:, pack.TAG:pack.TAG + 4]
    return out


def compact(blocks):
    """uint8[nb, 5120] (IQ2_XXS or Q2_K) -> uint8[nb, BLOCK]."""
    blocks = np.ascontiguousarray(blocks, np.uint8)
    return _single(blocks, _kinds(blocks))


def compact2(blocks):
    """uint8[nb, 5120] -> uint8[nb, 2, BLOCK], the qkv form (any kind)."""
    blocks = np.ascontiguousarray(blocks, np.uint8)
    kinds = _kinds(blocks)
    nb = blocks.shape[0]
    out = np.zeros((nb, 2, BLOCK), np.uint8)
    one = kinds != 12
    out[one, 0] = _single(blocks[one], kinds[one])
    b = blocks[~one]
    out[~one, 0] = b[:, :Q4K_SPLIT]
    out[~one, 1, :4096 - Q4K_SPLIT] = b[:, Q4K_SPLIT:4096]
    out[~one, 1, Q4K_A:Q4K_A + 256] = b[:, pack.A_OFF:pack.A_OFF + 256]
    out[~one, 1, Q4K_B:Q4K_B + 256] = b[:, pack.B_OFF:pack.B_OFF + 256]
    out[~one, 1, Q4K_D:Q4K_D + 256] = b[:, pack.D_OFF:pack.D_OFF + 256]
    out[:, 1, TAG:TAG + 4] = blocks[:, pack.TAG:pack.TAG + 4]
    return out


def _expand_single(c, kinds):
    nb = c.shape[0]
    out = np.zeros((nb, pack.BLOCK), np.uint8)
    iq2, q2k = kinds == 16, kinds == 10
    b = c[iq2]
    out[iq2, :3072] = b[:, :3072]
    out[iq2, pack.A_OFF:pack.A_OFF + 256] = b[:, IQ2_A:IQ2_A + 256]
    out[iq2, pack.D_OFF:pack.D_OFF + 128] = b[:, IQ2_D:IQ2_D + 128]
    b = c[q2k]
    out[q2k, :4096] = _q2_unpack(b[:, :2048])
    out[q2k, pack.A_OFF:pack.A_OFF + 512] = b[:, Q2K_AB:Q2K_AB + 512]
    out[q2k, pack.D_OFF:pack.D_OFF + 256] = b[:, Q2K_D:Q2K_D + 256]
    for k in (16, 10):
        out[kinds == k, pack.TAG:pack.TAG + 4] = _tag(k)
    return out


def expand(c):
    """uint8[nb, BLOCK] -> uint8[nb, 5120]."""
    c = np.ascontiguousarray(c, np.uint8)
    kinds = c[:, TAG:TAG + 4].copy().view('<u4')[:, 0]
    if np.any((kinds != 16) & (kinds != 10)):
        raise ValueError('unknown compact block tag')
    return _expand_single(c, kinds)


def expand2(c2):
    """uint8[nb, 2, BLOCK] -> uint8[nb, 5120]."""
    c2 = np.ascontiguousarray(c2, np.uint8)
    kinds = c2[:, 1, TAG:TAG + 4].copy().view('<u4')[:, 0]
    if np.any(~np.isin(kinds, (16, 10, 12))):
        raise ValueError('unknown compact block tag')
    out = np.zeros((c2.shape[0], pack.BLOCK), np.uint8)
    one = kinds != 12
    out[one] = _expand_single(c2[one, 0], kinds[one])
    b0, b1 = c2[~one, 0], c2[~one, 1]
    out[~one, :Q4K_SPLIT] = b0
    out[~one, Q4K_SPLIT:4096] = b1[:, :4096 - Q4K_SPLIT]
    out[~one, pack.A_OFF:pack.A_OFF + 256] = b1[:, Q4K_A:Q4K_A + 256]
    out[~one, pack.B_OFF:pack.B_OFF + 256] = b1[:, Q4K_B:Q4K_B + 256]
    out[~one, pack.D_OFF:pack.D_OFF + 256] = b1[:, Q4K_D:Q4K_D + 256]
    out[~one, pack.TAG:pack.TAG + 4] = _tag(12)
    return out


def layer_order(grid):
    """Compact block grid [nb_r, nb_c, BLOCK] -> bytes: band pairs, column block, band."""
    nb_r, nb_c = grid.shape[:2]
    if nb_r % 2:
        raise ValueError('row bands must pair up')
    return np.ascontiguousarray(grid.reshape(nb_r // 2, 2, nb_c, BLOCK).transpose(0, 2, 1, 3)).reshape(-1)


def layer_order2(grid2):
    """Two-object grid [nb_r, nb_c, 2, BLOCK] -> bytes: band pairs, column block, object, band.

    Each FIFO object carries one object of each band of the pair (core A, core B).
    """
    nb_r, nb_c = grid2.shape[:2]
    if nb_r % 2:
        raise ValueError('row bands must pair up')
    g = grid2.reshape(nb_r // 2, 2, nb_c, 2, BLOCK).transpose(0, 2, 3, 1, 4)
    return np.ascontiguousarray(g).reshape(-1)


def unorder(data, nb_r, nb_c):
    return np.asarray(data, np.uint8).reshape(nb_r // 2, nb_c, 2, BLOCK).transpose(0, 2, 1, 3).reshape(nb_r, nb_c, BLOCK)


def unorder2(data, nb_r, nb_c):
    g = np.asarray(data, np.uint8).reshape(nb_r // 2, nb_c, 2, 2, BLOCK)  # [pair, col, object, band, B]
    return g.transpose(0, 3, 1, 2, 4).reshape(nb_r, nb_c, 2, BLOCK)


def bf16_blocked(grid):
    """Compact grid -> 16384-byte bf16 blocks (row-block major), compact bytes first."""
    nb_r, nb_c = grid.shape[:2]
    out = np.zeros((nb_r, nb_c, 16384), np.uint8)
    out[:, :, :BLOCK] = grid
    return out.reshape(-1)
