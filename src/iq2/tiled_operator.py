"""Larger M tiles and explicitly non-projection diagnostic controls, eight cores."""

import hashlib
import numpy as np
from aie.dialects._aie_enum_gen import AIEArch
from aie.dialects.aie import T
from aie.helpers.util import v8bfp16ebs8
from aie.extras.dialects import arith
from aie.iron import Buffer, ExternalFunction, In, ObjectFifo, Out, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.utils.compile.jit.params import param
from iron.common import Built, Operator

from .kernel_source import source
from .sources import ROOT
from .tiled import tiled_taps, validate_tiled


class IQ2TiledProjection(Operator):
    M: int = param(array=True)
    K: int = param(array=True)
    N: int = param(array=True)
    rows: int = param(default=128, array=True)
    mode: str = param(default='full', array=True)
    lanes: int = param(default=8, array=True)
    a_words: int = param(derive=lambda op: op.rows * 32)
    c_words: int = param(derive=lambda op: op.rows * 8)
    q_bytes: int = param(derive=lambda op: op.N * (op.K // 256) * 66)
    A = In(M, K, dtype=np.uint16, obj_shape=(a_words,), depth=2)
    packed = In(q_bytes, dtype=np.uint8, obj_shape=(528,), per=(lanes,), depth=2)
    C = Out(M, N, dtype=np.uint16, obj_shape=(c_words,), per=(lanes,), depth=2)

    def validate(self):
        validate_tiled(self.M, self.K, self.N, self.rows, self.mode)
        if self.lanes != 8:
            raise ValueError('The tiled experiment fixes eight cores')

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p or self.dev.cols < 8:
            raise ValueError('Requires eight-column AIE2P')

    def build(self):
        weights_type = np.ndarray[(2048,), np.dtype[np.uint16]]
        bfp_type = np.ndarray[(256,), np.dtype[v8bfp16ebs8]]
        state_type = np.ndarray[(self.c_words,), np.dtype[np.float32]]
        code = source('ggml66', 'vector', target='aie') + (ROOT / 'src/iq2/fused_tile.cc').read_text()
        code += '\n#define IQ2_M_ROWS ' + str(self.rows) + '\n' + (ROOT / 'src/iq2/tiled_mac.cc').read_text()
        entrypoint = {'full': 'iq2_decode_n8', 'decode_pack': 'iq2_decode_n8',
                      'transfer': 'iq2_zero_output', 'mac_only': 'iq2_zero_bfp'}[self.mode]
        entry_types = {'iq2_decode_n8': [self.packed.obj_type, weights_type, bfp_type],
                       'iq2_zero_output': [self.C.obj_type], 'iq2_zero_bfp': [bfp_type]}[entrypoint]
        owner = ExternalFunction(entrypoint, source_string=code,
            arg_types=entry_types, compile_flags=['-O2', '-fno-unroll-loops'],
            symbol_prefix='p33t_' + hashlib.sha256(code.encode()).hexdigest()[:12])
        decode = owner if self.mode in ('full', 'decode_pack') else None
        mac = (owner.object_file.bind('iq2_mac64x8' if self.rows == 64 else 'iq2_mac_rows8',
            [self.A.obj_type, bfp_type, state_type, self.C.obj_type, np.int32, np.int32, np.int32])
            if self.mode in ('full', 'mac_only') else None)
        zero_output = (owner if self.mode == 'transfer' else owner.object_file.bind('iq2_zero_output', [self.C.obj_type])
                       if self.mode == 'decode_pack' else None)
        zero_bfp = owner if self.mode == 'mac_only' else None
        n_rounds, m_tiles, k_blocks = self.N // 64, self.M // self.rows, self.K // 256
        mode = self.mode
        a_fifo = ObjectFifo(self.A.obj_type, depth=2)
        q_handles, c_handles, workers = [], [], []

        def core(a_fifo, q_fifo, c_fifo, weights, blocked, state, decode, mac, zero_output, zero_bfp):
            if mode == 'mac_only':
                zero_bfp(blocked)
            for _ in range_(n_rounds):
                for _ in range_(m_tiles):
                    output = c_fifo.acquire(1)
                    if mode in ('transfer', 'decode_pack'):
                        zero_output(output)
                    for kb in range_(k_blocks):
                        packed = q_fifo.acquire(1)
                        if mode in ('full', 'decode_pack'):
                            decode(packed, weights, blocked)
                        q_fifo.release(1)
                        for s in range_(8):
                            a = a_fifo.acquire(1)
                            if mode in ('full', 'mac_only'):
                                kb32 = arith.index_cast(kb, to=T.i32())
                                s32 = arith.index_cast(s, to=T.i32())
                                first = arith.extui(T.i32(), (kb32 == 0) & (s32 == 0))
                                last = arith.extui(T.i32(), (kb32 == k_blocks - 1) & (s32 == 7))
                                mac(a, blocked, state, output, s32 * 32, first, last)
                            a_fifo.release(1)
                    c_fifo.release(1)

        for lane in range(8):
            q_fifo = ObjectFifo(self.packed.obj_type, depth=2)
            c_fifo = ObjectFifo(self.C.obj_type, depth=2)
            weights, blocked, state = Buffer(weights_type), Buffer(bfp_type), Buffer(state_type)
            workers.append(Worker(core, [a_fifo.cons(), q_fifo.cons(), c_fifo.prod(), weights, blocked, state,
                                         decode, mac, zero_output, zero_bfp], tile=Tile(lane, 2),
                                  data_size=4096, dynamic_objfifo_lowering=True))
            q_handles.append(q_fifo.prod())
            c_handles.append(c_fifo.cons())
        self.A.bind(a_fifo.prod())
        self.packed.bind(q_handles)
        self.C.bind(c_handles)
        return Built(workers)

    def sequence(self, rt):
        for n_round in range(self.N // 64):
            for mt in range(self.M // self.rows):
                group = TaskGroup()
                for lane in range(8):
                    a, q, c = tiled_taps(self.M, self.K, self.N, n_round * 8 + lane, mt, self.rows)
                    self.packed.fill(q, lane=lane, group=group, wait=True)
                    self.C.drain(c, lane=lane, group=group, wait=True)
                self.A.fill(a, group=group, wait=True)
                group.finish()
