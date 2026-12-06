"""IQ2 decode and useful projection in the same AIE core, no expanded DDR B."""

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

from .fused import input_taps, validate_shape
from .kernel_source import source
from .sources import ROOT


class IQ2FusedProjection(Operator):
    M: int = param(array=True)
    K: int = param(array=True)
    N: int = param(array=True)
    lanes: int = param(default=8, array=True)
    q_bytes: int = param(derive=lambda op: op.N * (op.K // 256) * 66)
    A = In(M, K, dtype=np.uint16, obj_shape=(2048,), depth=2)
    packed = In(q_bytes, dtype=np.uint8, obj_shape=(528,), per=(lanes,), depth=2)
    C = Out(M, N, dtype=np.uint16, obj_shape=(512,), per=(lanes,), depth=2)

    def validate(self):
        validate_shape(self.M, self.K, self.N, self.lanes)

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p or self.lanes > self.dev.cols:
            raise ValueError('The fused IQ2 prototype requires AIE2P and one column per lane')

    def build(self):
        weights_type = np.ndarray[(2048,), np.dtype[np.uint16]]
        bfp_type = np.ndarray[(256,), np.dtype[v8bfp16ebs8]]
        state_type = np.ndarray[(512,), np.dtype[np.float32]]
        code = source('ggml66', 'vector', target='aie') + (ROOT / 'src/iq2/fused_tile.cc').read_text()
        prefix = 'p33_' + hashlib.sha256(code.encode()).hexdigest()[:12]
        decode = ExternalFunction('iq2_decode_n8', source_string=code,
            arg_types=[self.packed.obj_type, weights_type, bfp_type], compile_flags=['-O2', '-fno-unroll-loops'],
            symbol_prefix=prefix)
        mac = decode.object_file.bind('iq2_mac64x8',
            [self.A.obj_type, bfp_type, state_type, self.C.obj_type, np.int32, np.int32, np.int32])
        n_rounds, m_tiles, k_blocks = self.N // (8 * self.lanes), self.M // 64, self.K // 256
        q_handles, c_handles, workers = [], [], []
        a_fifo = ObjectFifo(self.A.obj_type, depth=2)

        def core(a_fifo, q_fifo, c_fifo, weights, blocked, state, decode, mac):
            for _ in range_(n_rounds):
                for _ in range_(m_tiles):
                    output = c_fifo.acquire(1)
                    for kb in range_(k_blocks):
                        packed = q_fifo.acquire(1)
                        decode(packed, weights, blocked)
                        q_fifo.release(1)
                        for s in range_(8):
                            a = a_fifo.acquire(1)
                            kb32 = arith.index_cast(kb, to=T.i32())
                            s32 = arith.index_cast(s, to=T.i32())
                            first = arith.extui(T.i32(), (kb32 == 0) & (s32 == 0))
                            last = arith.extui(T.i32(), (kb32 == k_blocks - 1) & (s32 == 7))
                            mac(a, blocked, state, output, s32 * 32, first, last)
                            a_fifo.release(1)
                    c_fifo.release(1)

        for lane in range(self.lanes):
            q_fifo = ObjectFifo(self.packed.obj_type, depth=2)
            c_fifo = ObjectFifo(self.C.obj_type, depth=2)
            weights, blocked, state = Buffer(weights_type), Buffer(bfp_type), Buffer(state_type)
            workers.append(Worker(core, [a_fifo.cons(), q_fifo.cons(), c_fifo.prod(), weights, blocked, state, decode, mac],
                                  tile=Tile(lane, 2), data_size=4096, dynamic_objfifo_lowering=True))
            q_handles.append(q_fifo.prod())
            c_handles.append(c_fifo.cons())
        self.A.bind(a_fifo.prod())
        self.packed.bind(q_handles)
        self.C.bind(c_handles)
        return Built(workers)

    def sequence(self, rt):
        for n_round in range(self.N // (8 * self.lanes)):
            for m_tile in range(self.M // 64):
                group = TaskGroup()
                for lane in range(self.lanes):
                    a, q, c = input_taps(self.M, self.K, self.N, n_round * self.lanes + lane, m_tile)
                    self.packed.fill(q, lane=lane, group=group, wait=True)
                    self.C.drain(c, lane=lane, group=group, wait=True)
                # All lanes consume the same activation slice in lockstep.
                # One producer broadcasts it rather than rereading A per lane.
                self.A.fill(a, group=group, wait=True)
                group.finish()


class IQ2FusedTileCheck(Operator):
    """Diagnostic only: expose exactly the local BFP tile the fused MAC reads."""
    packed = In(528, dtype=np.uint8, obj_shape=(528,), depth=2)
    blocked = Out(256, dtype=v8bfp16ebs8, obj_shape=(256,), depth=2)

    def build(self):
        cache_type = np.ndarray[(2048,), np.dtype[np.uint16]]
        code = source('ggml66', 'vector', target='aie') + (ROOT / 'src/iq2/fused_tile.cc').read_text()
        decode = ExternalFunction('iq2_decode_n8', source_string=code,
            arg_types=[self.packed.obj_type, cache_type, self.blocked.obj_type],
            compile_flags=['-O2', '-fno-unroll-loops'],
            symbol_prefix='p33_check_' + hashlib.sha256(code.encode()).hexdigest()[:12])
        weights = Buffer(cache_type)
        incoming, outgoing = ObjectFifo(self.packed.obj_type, depth=2), ObjectFifo(self.blocked.obj_type, depth=2)

        def core(inputs, outputs, cache, decode):
            packed, blocked = inputs.acquire(1), outputs.acquire(1)
            decode(packed, cache, blocked)
            inputs.release(1)
            outputs.release(1)

        worker = Worker(core, [incoming.cons(), outgoing.prod(), weights, decode], data_size=4096)
        self.packed.bind(incoming.prod())
        self.blocked.bind(outgoing.cons())
        return Built([worker])
