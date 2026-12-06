"""Eight-core M=1 GEMV that reads GGUF matrix blocks (IQ2_XXS, Q2_K, Q4_K, Q5_K, BF16).

Weights stay in their original GGUF bytes. The only change is a lossless
permutation into groups of eight rows per K256 block, so each core receives
one contiguous tile per step. Decode and MAC run in the core; no expanded
weight matrix exists in DDR.
"""
import hashlib
from pathlib import Path
import numpy as np
from aie.dialects._aie_enum_gen import AIEArch
from aie.dialects.aie import T
from aie.extras.dialects import arith
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, ExternalFunction, In, ObjectFifo, Out, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.utils.compile.jit.params import param
from iron.common import Built, Operator
import fastflow_sdk_compiler

from .gguf_operator import GGUFDecode
from .kernel_source import source
from .sources import ROOT

# Bytes per K256 block of one row, per GGML type.
STRIDE = {16: 66, 10: 84, 12: 144, 13: 176, 30: 512}
NAMES = {16: 'IQ2_XXS', 10: 'Q2_K', 12: 'Q4_K', 13: 'Q5_K', 30: 'BF16'}


def validate(kind, k, n):
    if kind not in STRIDE:
        raise ValueError('Unsupported GGML type for GEMV: %r' % (kind,))
    if any(type(v) is not int or v <= 0 for v in (k, n)) or k % 256 or n % 64:
        raise ValueError('Expected K%256=0 and N%64=0 on eight cores')


def packed_offset(kind, k, row, kb):
    """Byte offset of (row, K-block) in the GEMV layout."""
    s, blocks = STRIDE[kind], k // 256
    return ((row // 8) * blocks + kb) * 8 * s + (row % 8) * s


def pack(kind, raw, k, n, *, inverse=False):
    """Row-major GGUF bytes [N][K/256][stride] <-> [N/8][K/256][8][stride]."""
    validate(kind, k, n)
    s, blocks = STRIDE[kind], k // 256
    data = np.frombuffer(raw, np.uint8)
    if data.size != n * blocks * s:
        raise ValueError('Matrix bytes do not match K/N/type')
    if inverse:
        out = data.reshape(n // 8, blocks, 8, s).transpose(0, 2, 1, 3)
    else:
        out = data.reshape(n // 8, 8, blocks, s).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(out).reshape(-1)


def taps(kind, k, n, lane):
    s, blocks, rounds = STRIDE[kind], k // 256, n // 64
    packet = blocks * 8 * s
    a = TensorAccessPattern((k,), offset=0, sizes=(rounds, k), strides=(0, 1))
    w = TensorAccessPattern((n * blocks * s,), offset=lane * packet, sizes=(rounds, packet), strides=(8 * packet, 1))
    c = TensorAccessPattern((n,), offset=lane * 8, sizes=(rounds, 8), strides=(64, 1))
    return a, w, c


def iq2_masks32():
    """Pinned IQ2 grid as 32-bit masks: bit j of the low half marks magnitude 8,
    bit j of the high half marks 25 (others are 43). Lossless re-encoding."""
    from .reference import codebooks
    grid, _ = codebooks()
    shifts = np.arange(8, dtype=np.uint32)
    m8 = ((grid == 8).astype(np.uint32) << shifts).sum(axis=1)
    m25 = ((grid == 25).astype(np.uint32) << shifts).sum(axis=1)
    if not np.all((grid == 8) | (grid == 25) | (grid == 43)): raise ValueError('Unexpected IQ2 grid magnitude')
    values = (m8 | (m25 << 16)).astype(np.uint32)
    return 'alignas(32) static const uint32_t IQ2_MASKS32[256] = {' + ','.join(map(str, values.tolist())) + '};\n'


def iq2_grid_lut():
    """Pinned IQ2 grid as an aie::lut<4, int32_t, int32_t> table for parallel_lookup.

    Key 2*idx + h returns bytes 4h..4h+3 of grid entry idx (512 int32 entries).
    Layout measured on the NPU (P6 probe): key k in lane l reads word
    (k>>3)*16 + (k&7) + 8*(l&1), lanes l%4 in {0,1} from _AB and {2,3} from _CD;
    so each 8-entry chunk is stored twice in a row and _AB/_CD are copies."""
    from .reference import codebooks
    grid, _ = codebooks()
    words = np.ascontiguousarray(grid).view('<u4').reshape(-1)  # key 2*idx+h
    assert words.size == 512
    chunks = words.reshape(64, 8)
    table = np.repeat(chunks[:, None, :], 2, axis=1).reshape(-1)
    body = ','.join(str(int(np.int32(np.uint32(v)))) for v in table)
    return ('alignas(aie::vector_decl_align) static int32_t IQ2_GRID_LUT_AB[%d] = {%s};\n'
            'alignas(aie::vector_decl_align) static int32_t IQ2_GRID_LUT_CD[%d] = {%s};\n') % (table.size, body, table.size, body)


def kquant_source(target='aie'):
    """Pinned IQ2 tables/decoder + mixed decoder with the vector K-quant path."""
    return (source('ggml66', 'vector', target=target) + iq2_masks32()
            + ('#include <aie_api/aie.hpp>\n' + iq2_grid_lut() if target == 'aie' else '')
            + (ROOT / 'src/iq2/gguf_kquant.cc').read_text() + (ROOT / 'src/iq2/gguf_fast.cc').read_text())


class KQuantDecode(GGUFDecode):
    """GGUFDecode batch operator built from gguf_kquant.cc (exhaustive checks only)."""
    source_sha: str = param(derive=lambda op: hashlib.sha256(kquant_source().encode()).hexdigest()[:16])
    # 1: entry gguf_decode_fast (IQ2 blocks through iq2_decode_fast).
    fast: int = param(default=0, array=True)

    def build(self):
        code = kquant_source()
        kernel = ExternalFunction('gguf_decode_fast' if self.fast else 'gguf_decode', source_string=code,
            arg_types=[self.packed.obj_type, self.output.obj_type], compile_flags=['-O2'] + ([] if self.fast else ['-fno-unroll-loops']),
            symbol_prefix='p41_kq%d_' % self.fast + hashlib.sha256(code.encode()).hexdigest()[:12])

        def core(incoming, outgoing, decode):
            q = incoming.acquire(1); w = outgoing.acquire(1)
            decode(q, w); incoming.release(1); outgoing.release(1)
        ins, outs, workers = [], [], []
        for lane in range(8):
            incoming = ObjectFifo(self.packed.obj_type, depth=2); outgoing = ObjectFifo(self.output.obj_type, depth=2)
            workers.append(Worker(core, [incoming.cons(), outgoing.prod(), kernel], tile=Tile(lane, 2),
                                  data_size=12288, stack_size=2048))
            ins.append(incoming.prod()); outs.append(outgoing.cons())
        self.packed.bind(ins); self.output.bind(outs)
        return Built(workers)


def kernel_source():
    return (kquant_source('aie') + (ROOT / 'src/iq2/gemv_tile.cc').read_text()
            + (ROOT / 'src/iq2/gguf_gemv.cc').read_text())


class GGUFGEMV(Operator):
    kind: int = param(array=True)
    K: int = param(array=True)
    N: int = param(array=True)
    lanes: int = param(default=8, array=True)
    stride: int = param(derive=lambda op: STRIDE[op.kind])
    tile_bytes: int = param(derive=lambda op: 8 * STRIDE[op.kind])
    q_bytes: int = param(derive=lambda op: op.N * (op.K // 256) * STRIDE[op.kind])
    # Kernel source hash keeps the compile cache from reusing a stale image.
    source_sha: str = param(derive=lambda op: hashlib.sha256(kernel_source().encode()).hexdigest()[:16])
    A = In(K, dtype=np.uint16, obj_shape=(256,), depth=2)
    packed = In(q_bytes, dtype=np.uint8, obj_shape=(tile_bytes,), per=(lanes,), depth=2)
    C = Out(N, dtype=np.uint16, obj_shape=(8,), per=(lanes,), depth=2)

    def validate(self):
        validate(self.kind, self.K, self.N)
        if self.lanes != 8:
            raise ValueError('GEMV fixes eight cores')

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p or self.dev.cols < 8:
            raise ValueError('Requires eight-column AIE2P')

    def build(self):
        w_type = np.ndarray[(2048,), np.dtype[np.uint16]]
        state_type = np.ndarray[(512,), np.dtype[np.float32]]
        code = kernel_source()
        include = Path(fastflow_sdk_compiler.__file__).parent / 'include'
        tag = hashlib.sha256((code + str(self.kind)).encode()).hexdigest()[:12]
        decode = ExternalFunction('gguf_gemv_decode', source_string=code,
            arg_types=[self.packed.obj_type, w_type],
            compile_flags=['-O2', '-fno-unroll-loops', '-I' + str(include), '-DGEMV_KIND=%d' % self.kind],
            symbol_prefix='p41_%d_%s_' % (self.kind, tag))
        mac = decode.object_file.bind('iq2_gemv_mac',
            [self.A.obj_type, w_type, state_type, self.C.obj_type, np.int32, np.int32])
        a_fifo = ObjectFifo(self.A.obj_type, depth=2)
        rounds, blocks = self.N // 64, self.K // 256
        workers, qs, cs = [], [], []

        def core(af, qf, cf, weights, state, decode, dot):
            for _ in range_(rounds):
                output = cf.acquire(1)
                for kb in range_(blocks):
                    a = af.acquire(1)
                    q = qf.acquire(1)
                    decode(q, weights)
                    qf.release(1)
                    k32 = arith.index_cast(kb, to=T.i32())
                    dot(a, weights, state, output, arith.extui(T.i32(), k32 == 0),
                        arith.extui(T.i32(), k32 == blocks - 1))
                    af.release(1)
                cf.release(1)

        for lane in range(8):
            qf, cf = ObjectFifo(self.packed.obj_type, depth=2), ObjectFifo(self.C.obj_type, depth=2)
            workers.append(Worker(core, [a_fifo.cons(), qf.cons(), cf.prod(), Buffer(w_type), Buffer(state_type),
                                         decode, mac],
                                  tile=Tile(lane, 2), data_size=4096, stack_size=2048,
                                  dynamic_objfifo_lowering=True))
            qs.append(qf.prod()); cs.append(cf.cons())
        self.A.bind(a_fifo.prod()); self.packed.bind(qs); self.C.bind(cs)
        return Built(workers)

    def sequence(self, rt):
        group = TaskGroup()
        for lane in range(8):
            a, q, c = taps(self.kind, self.K, self.N, lane)
            self.packed.fill(q, lane=lane, group=group, wait=True)
            self.C.drain(c, lane=lane, group=group, wait=True)
        self.A.fill(a, group=group, wait=True)
        group.finish()


A_TILE = 272  # 256 BF16 activations + 16 header words (first, last, padding)


def stream_activation(a):
    """A[K] BF16 bits -> K/256 tiles of 272 words with first/last flags."""
    a = np.asarray(a).view(np.uint16).reshape(-1, 256)
    out = np.zeros((a.shape[0], A_TILE), np.uint16)
    out[:, :256] = a
    out[0, 256] = 1
    out[-1, 257] = 1
    return out.reshape(-1)


def stream_result(c_full, k, n):
    """Per-tile outputs [N/8][K/256][8] -> final C[N] (last K block of each group)."""
    return np.asarray(c_full).reshape(n // 8, k // 256, 8)[:, -1, :].reshape(-1)


class GGUFGEMVStream(Operator):
    """Same arithmetic as GGUFGEMV; the core program does not depend on K or N.

    Cores loop forever, so one image per GGML type serves every shape; only the
    DMA instruction stream (sequence) is shape-specific.
    """
    kind: int = param(array=True)
    K: int = param(array=True)
    N: int = param(array=True)
    lanes: int = param(default=8, array=True)
    source_sha: str = param(derive=lambda op: hashlib.sha256(kernel_source().encode()).hexdigest()[:16])
    tile_bytes: int = param(derive=lambda op: 8 * STRIDE[op.kind])
    q_bytes: int = param(derive=lambda op: op.N * (op.K // 256) * STRIDE[op.kind])
    a_words: int = param(derive=lambda op: op.K // 256 * A_TILE)
    c_words: int = param(derive=lambda op: op.N * (op.K // 256))
    A = In(a_words, dtype=np.uint16, obj_shape=(A_TILE,), depth=2)
    packed = In(q_bytes, dtype=np.uint8, obj_shape=(tile_bytes,), per=(lanes,), depth=2)
    C = Out(c_words, dtype=np.uint16, obj_shape=(8,), per=(lanes,), depth=2)

    def validate(self):
        validate(self.kind, self.K, self.N)
        if self.lanes != 8:
            raise ValueError('GEMV fixes eight cores')

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p or self.dev.cols < 8:
            raise ValueError('Requires eight-column AIE2P')

    def build(self):
        import sys
        w_type = np.ndarray[(2048,), np.dtype[np.uint16]]
        state_type = np.ndarray[(512,), np.dtype[np.float32]]
        code = kernel_source()
        include = Path(fastflow_sdk_compiler.__file__).parent / 'include'
        tag = hashlib.sha256((code + str(self.kind)).encode()).hexdigest()[:12]
        decode = ExternalFunction('gguf_gemv_decode', source_string=code,
            arg_types=[self.packed.obj_type, w_type],
            compile_flags=['-O2', '-fno-unroll-loops', '-I' + str(include), '-DGEMV_KIND=%d' % self.kind],
            symbol_prefix='p41s_%d_%s_' % (self.kind, tag))
        mac = decode.object_file.bind('gguf_gemv_mac_hdr',
            [self.A.obj_type, w_type, state_type, self.C.obj_type])
        a_fifo = ObjectFifo(self.A.obj_type, depth=2)
        workers, qs, cs = [], [], []

        def core(af, qf, cf, weights, state, decode, dot):
            for _ in range_(sys.maxsize):
                a = af.acquire(1)
                q = qf.acquire(1)
                c = cf.acquire(1)
                decode(q, weights)
                qf.release(1)
                dot(a, weights, state, c)
                af.release(1)
                cf.release(1)

        for lane in range(8):
            qf, cf = ObjectFifo(self.packed.obj_type, depth=2), ObjectFifo(self.C.obj_type, depth=2)
            workers.append(Worker(core, [a_fifo.cons(), qf.cons(), cf.prod(), Buffer(w_type), Buffer(state_type),
                                         decode, mac],
                                  tile=Tile(lane, 2), data_size=4096, stack_size=2048,
                                  dynamic_objfifo_lowering=True))
            qs.append(qf.prod()); cs.append(cf.cons())
        self.A.bind(a_fifo.prod()); self.packed.bind(qs); self.C.bind(cs)
        return Built(workers)

    def sequence(self, rt):
        s, blocks, rounds = STRIDE[self.kind], self.K // 256, self.N // 64
        packet = blocks * 8 * s
        group = TaskGroup()
        for lane in range(8):
            q = TensorAccessPattern((self.q_bytes,), offset=lane * packet, sizes=(rounds, packet), strides=(8 * packet, 1))
            c = TensorAccessPattern((self.c_words,), offset=lane * blocks * 8, sizes=(rounds, blocks * 8),
                                    strides=(64 * blocks, 1))
            self.packed.fill(q, lane=lane, group=group, wait=True)
            self.C.drain(c, lane=lane, group=group, wait=True)
        a = TensorAccessPattern((self.a_words,), offset=0, sizes=(rounds, self.a_words), strides=(0, 1))
        self.A.fill(a, group=group, wait=True)
        group.finish()


def pack_rows(kind, raw, k, n, group):
    """Row-major GGUF bytes -> [N/group][K/256][group][stride] (lossless permutation)."""
    s, blocks = STRIDE[kind], k // 256
    data = np.frombuffer(raw, np.uint8)
    if n % group or data.size != n * blocks * s:
        raise ValueError('Matrix bytes do not match K/N/type')
    return np.ascontiguousarray(data.reshape(n // group, group, blocks, s).transpose(0, 2, 1, 3)).reshape(-1)


def stream_result32(c_full, k, n):
    return np.asarray(c_full).reshape(n // 32, k // 256, 32)[:, -1, :].reshape(-1)


class GGUFGEMV32(Operator):
    """GGUFGEMVStream on all 32 cores (8 columns x 4 rows).

    Each column receives 32 rows per K block (weights packed in groups of 32
    rows), its memory tile splits them into four 8-row tiles and joins the four
    8-value outputs. The core program is the same as GGUFGEMVStream.
    """
    kind: int = param(array=True)
    K: int = param(array=True)
    N: int = param(array=True)
    source_sha: str = param(derive=lambda op: hashlib.sha256(kernel_source().encode()).hexdigest()[:16])
    tile_bytes: int = param(derive=lambda op: 8 * STRIDE[op.kind])
    col_bytes: int = param(derive=lambda op: 32 * STRIDE[op.kind])
    q_bytes: int = param(derive=lambda op: op.N * (op.K // 256) * STRIDE[op.kind])
    a_words: int = param(derive=lambda op: op.K // 256 * A_TILE)
    c_words: int = param(derive=lambda op: op.N * (op.K // 256))
    lanes: int = param(default=8, array=True)
    # Diagnostic only (timing controls, wrong results): 1 skips decode, 2 skips MAC, 3 both.
    diag: int = param(default=0, array=True)
    # P6: IQ2_XXS decode+MAC fused in one call (same bits as the separate path).
    fused: int = param(default=1, array=True)
    A = In(a_words, dtype=np.uint16, obj_shape=(A_TILE,), depth=2)
    packed = In(q_bytes, dtype=np.uint8, obj_shape=(col_bytes,), per=(lanes,), depth=2)
    C = Out(c_words, dtype=np.uint16, obj_shape=(32,), per=(lanes,), depth=2)

    def validate(self):
        validate(self.kind, self.K, self.N)
        if self.N % 256:
            raise ValueError('32-core GEMV needs N%256=0')

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p or self.dev.cols < 8:
            raise ValueError('Requires eight-column AIE2P')

    def build(self):
        import sys
        w_type = np.ndarray[(2048,), np.dtype[np.uint16]]
        state_type = np.ndarray[(512,), np.dtype[np.float32]]
        tile_bytes = 8 * STRIDE[self.kind]
        tile_type = np.ndarray[(tile_bytes,), np.dtype[np.uint8]]
        c8_type = np.ndarray[(8,), np.dtype[np.uint16]]
        code = kernel_source()
        include = Path(fastflow_sdk_compiler.__file__).parent / 'include'
        tag = hashlib.sha256((code + str(self.kind) + str(self.diag) + str(self.fused)).encode()).hexdigest()[:12]
        # P6: loops unrolled (about 6% faster on the fast IQ2 decoder); diag 4 restores -fno-unroll-loops.
        flags = ['-O2', '-I' + str(include), '-DGEMV_KIND=%d' % self.kind]
        if self.diag & 3: flags.append('-DGEMV_DIAG=%d' % (self.diag & 3))
        if self.diag & 4: flags.append('-fno-unroll-loops')
        if self.diag & 8: flags = ['-O3' if f == '-O2' else f for f in flags]
        if self.diag & 16: flags.append('-DGEMV_FAST_IQ2=0')  # previous IQ2 decoder, for comparison
        if (self.diag >> 5) & 7: flags.append('-DFAST_DIAG=%d' % ((self.diag >> 5) & 7))  # inner decoder timing controls
        if self.diag & 256: flags.append('-DIQ2_VLUT=0')  # scalar IQ2_MASKS32 lookups, for comparison
        decode = ExternalFunction('gguf_gemv_decode', source_string=code, arg_types=[tile_type, w_type],
            compile_flags=flags, symbol_prefix='p41x_%d_%s_' % (self.kind, tag))
        mac = decode.object_file.bind('gguf_gemv_mac_hdr', [self.A.obj_type, w_type, state_type, c8_type])
        fused = (self.kind == 16 and self.fused and not self.diag & 16)
        if fused:
            fuse = decode.object_file.bind('gguf_gemv_iq2_fused', [self.A.obj_type, tile_type, state_type, c8_type])
        a_fifo = ObjectFifo(self.A.obj_type, depth=2)
        workers, qs, cs = [], [], []

        def core_fused(af, qf, cf, state, fuse):
            for _ in range_(sys.maxsize):
                a = af.acquire(1)
                q = qf.acquire(1)
                c = cf.acquire(1)
                fuse(a, q, state, c)
                qf.release(1)
                af.release(1)
                cf.release(1)

        def core(af, qf, cf, weights, state, decode, dot):
            for _ in range_(sys.maxsize):
                a = af.acquire(1)
                q = qf.acquire(1)
                c = cf.acquire(1)
                decode(q, weights)
                qf.release(1)
                dot(a, weights, state, c)
                af.release(1)
                cf.release(1)

        for col in range(8):
            qcol = ObjectFifo(self.packed.obj_type, depth=2)
            ccol = ObjectFifo(self.C.obj_type, depth=2)
            parts = qcol.cons().split([j * tile_bytes for j in range(4)], tile=Tile(col, 1),
                                      obj_types=[tile_type] * 4, depths=[2] * 4)
            outs = ccol.prod().join([j * 8 for j in range(4)], tile=Tile(col, 1),
                                    obj_types=[c8_type] * 4, depths=[2] * 4)
            for j in range(4):
                if fused:
                    workers.append(Worker(core_fused, [a_fifo.cons(), parts[j].cons(), outs[j].prod(),
                                                       Buffer(state_type), fuse],
                                          tile=Tile(col, 2 + j), data_size=12288, stack_size=3072,
                                          dynamic_objfifo_lowering=True))
                    continue
                workers.append(Worker(core, [a_fifo.cons(), parts[j].cons(), outs[j].prod(), Buffer(w_type),
                                             Buffer(state_type), decode, mac],
                                      tile=Tile(col, 2 + j), data_size=12288, stack_size=2048,
                                      dynamic_objfifo_lowering=True))
            qs.append(qcol.prod()); cs.append(ccol.cons())
        self.A.bind(a_fifo.prod()); self.packed.bind(qs); self.C.bind(cs)
        return Built(workers)

    def sequence(self, rt):
        blocks, rounds = self.K // 256, self.N // 256
        chunk = blocks * 32 * STRIDE[self.kind]
        group = TaskGroup()
        for col in range(8):
            q = TensorAccessPattern((self.q_bytes,), offset=col * chunk, sizes=(rounds, chunk), strides=(8 * chunk, 1))
            c = TensorAccessPattern((self.c_words,), offset=col * blocks * 32, sizes=(rounds, blocks * 32),
                                    strides=(8 * blocks * 32, 1))
            self.packed.fill(q, lane=col, group=group, wait=True)
            self.C.drain(c, lane=col, group=group, wait=True)
        a = TensorAccessPattern((self.a_words,), offset=0, sizes=(rounds, self.a_words), strides=(0, 1))
        self.A.fill(a, group=group, wait=True)
        group.finish()


def a_tile_m(m):
    """Prompt A tile: m rows of 256 BF16 + 16 header words (first, last, padding)."""
    return m * 256 + 16


def stream_activation_m(a, m):
    """A[m][K] BF16 bits -> K/256 tiles of a_tile_m(m) words ([row][256] then header)."""
    a = np.asarray(a).view(np.uint16).reshape(m, -1, 256).transpose(1, 0, 2)
    blocks = a.shape[0]
    out = np.zeros((blocks, a_tile_m(m)), np.uint16)
    out[:, :m * 256] = a.reshape(blocks, -1)
    out[0, m * 256] = 1
    out[-1, m * 256 + 1] = 1
    return out.reshape(-1)


def stream_result32_m(c_full, k, n, m):
    """[N/32][K/256][32][m] -> C[m][N] (last K block of each 32-row group)."""
    return np.asarray(c_full).reshape(n // 32, k // 256, 32, m)[:, -1].reshape(n, m).T.copy()


class GGUFGEMV32M(Operator):
    """Prompt GEMV on 32 cores: M activation rows per tile, weights decoded once.

    Same tiling as GGUFGEMV32 (32 weight rows per column, four 8-row core tiles).
    Each output equals GGUFGEMV32 on that activation row (same accumulation).
    Supports IQ2_XXS (decoder of gguf_fast.cc) and BF16.
    """
    kind: int = param(array=True)
    K: int = param(array=True)
    N: int = param(array=True)
    M: int = param(default=8, array=True)
    source_sha: str = param(derive=lambda op: hashlib.sha256(kernel_source().encode()).hexdigest()[:16])
    col_bytes: int = param(derive=lambda op: 32 * STRIDE[op.kind])
    q_bytes: int = param(derive=lambda op: op.N * (op.K // 256) * STRIDE[op.kind])
    a_words: int = param(derive=lambda op: op.K // 256 * a_tile_m(op.M))
    a_tile: int = param(derive=lambda op: a_tile_m(op.M))
    c_words: int = param(derive=lambda op: op.N * (op.K // 256) * op.M)
    c_col: int = param(derive=lambda op: 32 * op.M)
    lanes: int = param(default=8, array=True)
    A = In(a_words, dtype=np.uint16, obj_shape=(a_tile,), depth=2)
    packed = In(q_bytes, dtype=np.uint8, obj_shape=(col_bytes,), per=(lanes,), depth=2)
    C = Out(c_words, dtype=np.uint16, obj_shape=(c_col,), per=(lanes,), depth=2)

    def validate(self):
        validate(self.kind, self.K, self.N)
        if self.kind not in (16, 30) or self.N % 256 or self.M < 2 or self.M > 16:
            raise ValueError('Prompt GEMV: IQ2_XXS/BF16, N%256=0, 2<=M<=16')

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p or self.dev.cols < 8:
            raise ValueError('Requires eight-column AIE2P')

    def build(self):
        import sys
        m = self.M
        tile_bytes = 8 * STRIDE[self.kind]
        tile_type = np.ndarray[(tile_bytes,), np.dtype[np.uint8]]
        a_type = np.ndarray[(a_tile_m(m),), np.dtype[np.uint16]]
        state_type = np.ndarray[(8 * m * 64,), np.dtype[np.float32]]
        c_type = np.ndarray[(8 * m,), np.dtype[np.uint16]]
        code = kernel_source()
        include = Path(fastflow_sdk_compiler.__file__).parent / 'include'
        tag = hashlib.sha256((code + 'M%d_%d' % (m, self.kind)).encode()).hexdigest()[:12]
        kernel = ExternalFunction('gguf_gemv_m', source_string=code, arg_types=[a_type, tile_type, state_type, c_type],
            # Scalar IQ2 lookups here: the vector LUT tables (8 KiB) do not fit next to
            # the M-row activation tiles and the FP32 state.
            compile_flags=['-O2', '-I' + str(include), '-DGEMV_KIND=%d' % self.kind, '-DGEMV_M=%d' % m, '-DIQ2_VLUT=0'],
            symbol_prefix='p6m_%d_%d_%s_' % (self.kind, m, tag))
        a_fifo = ObjectFifo(a_type, depth=2)
        workers, qs, cs = [], [], []

        def core(af, qf, cf, state, run):
            for _ in range_(sys.maxsize):
                a = af.acquire(1)
                q = qf.acquire(1)
                c = cf.acquire(1)
                run(a, q, state, c)
                qf.release(1)
                af.release(1)
                cf.release(1)

        for col in range(8):
            qcol = ObjectFifo(self.packed.obj_type, depth=2)
            ccol = ObjectFifo(self.C.obj_type, depth=2)
            parts = qcol.cons().split([j * tile_bytes for j in range(4)], tile=Tile(col, 1),
                                      obj_types=[tile_type] * 4, depths=[2] * 4)
            outs = ccol.prod().join([j * 8 * m for j in range(4)], tile=Tile(col, 1),
                                    obj_types=[c_type] * 4, depths=[2] * 4)
            for j in range(4):
                workers.append(Worker(core, [a_fifo.cons(), parts[j].cons(), outs[j].prod(), Buffer(state_type), kernel],
                                      tile=Tile(col, 2 + j), data_size=4096, stack_size=3072,
                                      dynamic_objfifo_lowering=True))
            qs.append(qcol.prod()); cs.append(ccol.cons())
        self.A.bind(a_fifo.prod()); self.packed.bind(qs); self.C.bind(cs)
        return Built(workers)

    def sequence(self, rt):
        m, blocks, rounds = self.M, self.K // 256, self.N // 256
        chunk = blocks * 32 * STRIDE[self.kind]
        group = TaskGroup()
        for col in range(8):
            q = TensorAccessPattern((self.q_bytes,), offset=col * chunk, sizes=(rounds, chunk), strides=(8 * chunk, 1))
            c = TensorAccessPattern((self.c_words,), offset=col * blocks * 32 * m, sizes=(rounds, blocks * 32 * m),
                                    strides=(8 * blocks * 32 * m, 1))
            self.packed.fill(q, lane=col, group=group, wait=True)
            self.C.drain(c, lane=col, group=group, wait=True)
        a = TensorAccessPattern((self.a_words,), offset=0, sizes=(rounds, self.a_words), strides=(0, 1))
        self.A.fill(a, group=group, wait=True)
        group.finish()
