"""P8: prompt projections on the NPU straight from a P7.1 layer blob.

``PrefillProj`` multiplies one projection of a layer (q, o, up_gate or down;
one-object IQ2P blocks: IQ2_XXS or Q2_K) by M tokens. It reads the weights
in the blob the fused decode layer uses (``layer_order``: pairs of 32-row
bands, then column block, then band), so the prompt needs no second copy.

Geometry: 8 columns x 4 cores. Column ``col`` takes the band pairs
``col, col + 8, ...``; its memtile splits each (band A, band B) object of one
column block in two and sends each half to two cores. Tokens come in groups
of G that alternate between the two (core 0: tokens 0..G-1, 2G..3G-1, ...;
core 1: G..2G-1, ...). ``groups`` (per core, at most M/2G) sets how many
groups the cores compute: a call with few tokens skips the empty ones and
costs proportionally less. Every core reads all M tokens'
activations of each column block (one broadcast), accumulates M/2 x 32 fp32
(``prefill_proj.cc``, iq2p_m.h) and, after the last column block, sends them.

One core program (one xclbin) serves every shape: the column-block count and
the rounds come from runtime parameters; each shape has its own sequence.
"""
import hashlib
from pathlib import Path

import numpy as np
from aie.dialects._aie_enum_gen import AIEArch
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, ExternalFunction, In, ObjectFifo, Out, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.utils.compile.jit.params import param, per_call
import fastflow_sdk_compiler

from iron.common import Built, Operator, Rtp

HERE = Path(__file__).resolve().parent
BLOCK = 3584          # compact IQ2P object (compact.py)
COLS = 8
SOURCES = ('prefill_proj.cc', 'iq2p_m.h', 'iq2p.h')


def kernel_source():
    return (HERE / 'prefill_proj.cc').read_text()


def sources_digest():
    h = hashlib.sha256()
    for name in SOURCES:
        h.update((HERE / name).read_bytes())
    return h.hexdigest()[:16]


class PrefillProj(Operator):
    """Y[m][n] = W x_m for M tokens, W one projection of a P7.1 layer blob.

    A: K/256 tiles of [M][256] bf16 (bits as uint16), column block major.
    W: the whole layer blob (blob_bytes); the projection starts at byte offset.
    C: [N/64][2][2][M/2][32] fp32: band pair, core of the band, band in pair,
    local token, row; local token l of core h is token 2G(l // G) + hG + l % G.
    """
    blob_bytes: int = param()
    offset: int = param()
    K: int = param()
    N: int = param()
    M: int = param(default=16, array=True)
    G: int = param(default=4, array=True)
    groups: int = param(default=0)  # 0: all M/2G (not array: one core program for every count)
    source_sha: str = param(derive=lambda op: sources_digest(), array=True)
    a_words: int = param(derive=lambda op: op.K // 256 * op.M * 256)
    a_tile: int = param(derive=lambda op: op.M * 256)
    c_words: int = param(derive=lambda op: op.N * op.M)
    c_col: int = param(derive=lambda op: 2 * op.M * 32)  # 4 cores x M/2 tokens x 32 rows
    k_blocks = per_call(derive=lambda op: op.K // 256)
    rounds = per_call(derive=lambda op: op.N // 64 // COLS)
    active = per_call(derive=lambda op: op.groups or op.M // 2 // op.G)
    lanes: int = param(default=COLS, array=True)
    A = In(a_words, dtype=np.uint16, obj_shape=(a_tile,), depth=2)
    W = In(blob_bytes, dtype=np.uint8, obj_shape=(2 * BLOCK,), per=(lanes,), depth=2)
    C = Out(c_words, dtype=np.float32, obj_shape=(c_col,), per=(lanes,), depth=2)

    def validate(self):
        if self.K % 256 or self.N % (64 * COLS):
            raise ValueError('PrefillProj: K % 256 == 0 and N % 512 == 0')
        if self.M % (2 * self.G) or not 2 <= self.M <= 32:
            raise ValueError('PrefillProj: M a multiple of 2 G, at most 32')
        if not 0 <= self.groups <= self.M // 2 // self.G:
            raise ValueError('PrefillProj: groups between 1 and M/2G (0: all)')
        if self.offset % 4 or self.offset + self.N * self.K // 8192 * BLOCK > self.blob_bytes:
            raise ValueError('PrefillProj: the projection lies outside the blob')

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p or self.dev.cols < COLS:
            raise ValueError('PrefillProj: requires an eight-column AIE2P')

    def build(self):
        m = self.M
        a_type = np.ndarray[(m * 256,), np.dtype[np.uint16]]
        w_type = np.ndarray[(BLOCK,), np.dtype[np.uint8]]
        pair_type = np.ndarray[(2 * BLOCK,), np.dtype[np.uint8]]
        h = m // 2
        state_type = np.ndarray[(h * 32,), np.dtype[np.float32]]
        y_type = np.ndarray[(h * 32,), np.dtype[np.float32]]
        ycol_type = np.ndarray[(2 * m * 32,), np.dtype[np.float32]]
        include = Path(fastflow_sdk_compiler.__file__).parent / 'include'
        run = ExternalFunction('p8_prefill_run', source_string=kernel_source(),
                               arg_types=[a_type, w_type, state_type, np.int32, np.int32, np.int32],
                               compile_flags=['-O2', '-I' + str(HERE), '-I' + str(include), '-DP8_M=%d' % h,
                                              '-DP8_G=%d' % self.G],
                               symbol_prefix='p8m%dg%d_%s_' % (m, self.G, self.source_sha))
        store = run.object_file.bind('p8_prefill_store', [state_type, y_type])
        a_fifo = ObjectFifo(a_type, depth=2)
        rtps = [Rtp([self.k_blocks, self.rounds, self.active]) for _ in range(4 * COLS)]

        def make_core(tok0):
            def core(af, wf, yf, state, run, store, rtp):
                words = rtp.read()
                nk, nr, ng = words[self.k_blocks], words[self.rounds], words[self.active]
                for _ in range_(nr):
                    for k in range_(nk):
                        a, w = af.acquire(1), wf.acquire(1)
                        run(a, w, state, k, tok0, ng)
                        af.release(1)
                        wf.release(1)
                    y = yf.acquire(1)
                    store(state, y)
                    yf.release(1)
            return core

        workers, ws, ys = [], [], []
        for col in range(COLS):
            wcol = ObjectFifo(pair_type, depth=2)
            ycol = ObjectFifo(ycol_type, depth=2)
            parts = wcol.cons().split([0, BLOCK], tile=Tile(col, 1), obj_types=[w_type] * 2, depths=[2, 2])
            # Output slot j: token half j // 2, band j % 2.
            outs = ycol.prod().join([j * h * 32 for j in range(4)], tile=Tile(col, 1), obj_types=[y_type] * 4,
                                    depths=[2] * 4)
            for j in range(4):
                i = 4 * col + j
                workers.append(Worker(make_core((j // 2) * self.G), [a_fifo.cons(), parts[j % 2].cons(), outs[j].prod(),
                                                               Buffer(state_type), run, store, rtps[i]],
                                      tile=Tile(col, 2 + j), stack_size=6144))
            ws.append(wcol.prod()); ys.append(ycol.cons())
        self.A.bind(a_fifo.prod()); self.W.bind(ws); self.C.bind(ys)
        return Built(workers, rtps)

    def sequence(self, rt):
        nb_c, rounds = self.K // 256, self.N // 64 // COLS
        pair_bytes = nb_c * 2 * BLOCK
        ycol = 2 * self.M * 32
        group = TaskGroup()
        for col in range(COLS):
            w = TensorAccessPattern((self.blob_bytes,), offset=self.offset + col * pair_bytes,
                                    sizes=(rounds, 2 * nb_c, BLOCK), strides=(COLS * pair_bytes, BLOCK, 1))
            c = TensorAccessPattern((self.c_words,), offset=col * ycol, sizes=(rounds, ycol), strides=(COLS * ycol, 1))
            self.W.fill(w, lane=col, group=group, wait=True)
            self.C.drain(c, lane=col, group=group, wait=True)
        a = TensorAccessPattern((self.a_words,), offset=0, sizes=(rounds, self.a_words), strides=(0, 1))
        self.A.fill(a, group=group, wait=True)
        group.finish()


def pack_activations(x, m):
    """x [count][K] bf16 bits (count <= m) -> A words: [K/256][m][256], zero rows past count."""
    x = np.asarray(x).view(np.uint16)
    count, k = x.shape
    out = np.zeros((k // 256, m, 256), np.uint16)
    out[:, :count] = x.reshape(count, k // 256, 256).transpose(1, 0, 2)
    return out.reshape(-1)


def token_order(m, g):
    """Token of each (core of the band, local token) slot of C, as an [2][m/2] array."""
    l = np.arange(m // 2)
    return np.stack([2 * g * (l // g) + h * g + l % g for h in range(2)])


def unpack_result(c, n, m, count, g=4):
    """C [N/64][2 cores][2 bands][m/2][32] fp32 -> Y [count][N]."""
    c = np.asarray(c, np.float32).reshape(n // 64, 2, 2, m // 2, 32)
    y = np.empty((m, n), np.float32)
    y[token_order(m, g).reshape(-1)] = c.transpose(1, 3, 0, 2, 4).reshape(m, n)
    return np.ascontiguousarray(y[:count])
