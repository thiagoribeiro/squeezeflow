"""Eight-core M=1 IQ2 GEMV and an independent, expanded BF16 SDK control."""

import hashlib
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
from aie.dialects._aie_enum_gen import AIEArch
from aie.dialects.aie import T
from aie.extras.dialects import arith
from aie.iron import Buffer, ExternalFunction, In, ObjectFifo, Out, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernels import mv
from aie.utils.compile.jit.params import param
from iron.common import Built, Operator
import fastflow_sdk_compiler

from .gemv import gemv_taps, validate_gemv
from .fast import decoder_source, decoder_stride
from .sources import ROOT


class IQ2GEMV(Operator):
    K: int = param(array=True)
    N: int = param(array=True)
    lanes: int = param(default=8, array=True)
    mode: str = param(default='full', array=True)
    decoder: str = param(default='vector', array=True)
    stride: int = param(derive=lambda op: decoder_stride(op.decoder))
    q_tile_bytes: int = param(derive=lambda op: 8 * op.stride)
    q_bytes: int = param(derive=lambda op: op.N * (op.K // 256) * op.stride)
    A = In(K, dtype=np.uint16, obj_shape=(256,), depth=2)
    packed = In(q_bytes, dtype=np.uint8, obj_shape=(q_tile_bytes,), per=(lanes,), depth=2)
    C = Out(N, dtype=np.uint16, obj_shape=(8,), per=(lanes,), depth=2)

    def validate(self):
        validate_gemv(self.K, self.N)
        decoder_stride(self.decoder)
        if self.lanes != 8:
            raise ValueError('GEMV fixes eight cores')
        if self.mode not in ('full', 'transfer', 'decode_only', 'mac_only'):
            raise ValueError('Unknown GEMV profiling mode')

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p or self.dev.cols < 8:
            raise ValueError('Requires eight-column AIE2P')

    def build(self):
        w_type = np.ndarray[(2048,), np.dtype[np.uint16]]
        state_type = np.ndarray[(512,), np.dtype[np.float32]]
        code = decoder_source(self.decoder, target='aie') + (ROOT / 'src/iq2/gemv_tile.cc').read_text()
        include = Path(fastflow_sdk_compiler.__file__).parent / 'include'
        entry = {'full': 'iq2_gemv_decode', 'decode_only': 'iq2_gemv_decode',
                 'transfer': 'iq2_gemv_zero_output', 'mac_only': 'iq2_gemv_zero_weights'}[self.mode]
        entry_types = {'iq2_gemv_decode': [self.packed.obj_type, w_type],
                       'iq2_gemv_zero_output': [self.C.obj_type], 'iq2_gemv_zero_weights': [w_type]}
        owner = ExternalFunction(entry, source_string=code,
            arg_types=entry_types[entry],
            compile_flags=['-O2', '-fno-unroll-loops', '-I' + str(include)],
            symbol_prefix='p35_' + hashlib.sha256(code.encode()).hexdigest()[:12])
        decode = owner if self.mode in ('full', 'decode_only') else None
        mac = (owner.object_file.bind('iq2_gemv_mac',
               [self.A.obj_type, w_type, state_type, self.C.obj_type, np.int32, np.int32])
               if self.mode in ('full', 'mac_only') else None)
        zero_weights = owner if self.mode == 'mac_only' else None
        zero_output = (owner if self.mode == 'transfer' else owner.object_file.bind('iq2_gemv_zero_output', [self.C.obj_type])
                       if self.mode == 'decode_only' else None)
        a_fifo = ObjectFifo(self.A.obj_type, depth=2)
        workers, qs, cs = [], [], []
        rounds, blocks = self.N // 64, self.K // 256
        mode = self.mode

        def core(af, qf, cf, weights, state, decode, dot, zero_w, zero_c):
            if mode == 'mac_only':
                zero_w(weights)
            for _ in range_(rounds):
                output = cf.acquire(1)
                if mode in ('transfer', 'decode_only'):
                    zero_c(output)
                for kb in range_(blocks):
                    a = af.acquire(1)
                    q = qf.acquire(1)
                    if mode in ('full', 'decode_only'):
                        decode(q, weights)
                    qf.release(1)
                    if mode in ('full', 'mac_only'):
                        k32 = arith.index_cast(kb, to=T.i32())
                        dot(a, weights, state, output, arith.extui(T.i32(), k32 == 0),
                            arith.extui(T.i32(), k32 == blocks - 1))
                    af.release(1)
                cf.release(1)

        for lane in range(8):
            qf, cf = ObjectFifo(self.packed.obj_type, depth=2), ObjectFifo(self.C.obj_type, depth=2)
            workers.append(Worker(core, [a_fifo.cons(), qf.cons(), cf.prod(), Buffer(w_type), Buffer(state_type),
                                         decode, mac, zero_weights, zero_output],
                                  tile=Tile(lane, 2), data_size=4096, dynamic_objfifo_lowering=True))
            qs.append(qf.prod()); cs.append(cf.cons())
        self.A.bind(a_fifo.prod()); self.packed.bind(qs); self.C.bind(cs)
        return Built(workers)

    def sequence(self, rt):
        group = TaskGroup()
        for lane in range(8):
            a, q, c = gemv_taps(self.K, self.N, lane, stride=self.stride)
            self.packed.fill(q, lane=lane, group=group, wait=True)
            self.C.drain(c, lane=lane, group=group, wait=True)
        self.A.fill(a, group=group, wait=True)
        group.finish()


class BF16GEMVControl(Operator):
    K: int = param(array=True)
    N: int = param(array=True)
    lanes: int = param(default=8, array=True)
    w_words: int = param(derive=lambda op: op.K * 8)
    A = In(K, dtype=bfloat16, obj_shape=(K,), depth=2)
    W = In(N, K, dtype=bfloat16, obj_shape=(w_words,), per=(lanes,), depth=1)
    C = Out(N, dtype=bfloat16, obj_shape=(8,), per=(lanes,), depth=2)

    def validate(self):
        validate_gemv(self.K, self.N)
        if self.lanes != 8:
            raise ValueError('GEMV fixes eight cores')
        if self.K > 1536:
            raise ValueError('Expanded test-only control is limited to K<=1536')

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p or self.dev.cols < 8:
            raise ValueError('Requires eight-column AIE2P')

    def tolerance(self):
        return mv(dim_m=8, dim_k=self.K, input_dtype=bfloat16, output_dtype=bfloat16, vec_size=64).contract.tolerance

    def reference(self, A, W):
        return np.asarray(W, np.float32) @ np.asarray(A, np.float32)

    def build(self):
        kernel = mv(dim_m=8, dim_k=self.K, input_dtype=bfloat16, output_dtype=bfloat16, vec_size=64)
        af = ObjectFifo(self.A.obj_type, depth=2)
        workers, ws, cs = [], [], []
        rounds = self.N // 64

        def core(a_h, w_h, c_h, dot):
            a = a_h.acquire(1)
            for _ in range_(rounds):
                w = w_h.acquire(1)
                c = c_h.acquire(1)
                dot(8, 0, w, a, c)
                w_h.release(1); c_h.release(1)
            a_h.release(1)

        for lane in range(8):
            wf, cf = ObjectFifo(self.W.obj_type, depth=1), ObjectFifo(self.C.obj_type, depth=2)
            workers.append(Worker(core, [af.cons(), wf.cons(), cf.prod(), kernel], tile=Tile(lane, 2),
                                  data_size=4096, dynamic_objfifo_lowering=True))
            ws.append(wf.prod()); cs.append(cf.cons())
        self.A.bind(af.prod()); self.W.bind(ws); self.C.bind(cs)
        return Built(workers)

    def sequence(self, rt):
        group = TaskGroup()
        for lane in range(8):
            a, w, c = gemv_taps(self.K, self.N, lane, control=True)
            self.W.fill(w, lane=lane, group=group, wait=True)
            self.C.drain(c, lane=lane, group=group, wait=True)
        self.A.fill(a, group=group, wait=True)
        group.finish()
