"""Isolated one-core IRON IQ2_XXS decoder; original and soa74-v1 input layouts."""

import hashlib
import numpy as np
from aie.dialects._aie_enum_gen import AIEArch
from aie.iron import ExternalFunction, In, ObjectFifo, Out, Worker
from aie.iron.kernels import KernelContract
from aie.utils.compile.jit.markers import In as KernelIn, Out as KernelOut
from aie.utils.compile.jit.params import param
from aie.utils.verify import Tolerance
from iron.common import Built, Operator

from .kernel_source import source
from .reference import bf16_bits, decode_ggml, decode_soa


class IQ2Decode(Operator):
    nblocks: int = param()
    weight_layout: str = param(default='soa74', array=True)
    variant: str = param(default='scalar', array=True)
    stride: int = param(derive=lambda op: 74 if op.weight_layout == 'soa74' else 66)
    packed_bytes: int = param(derive=lambda op: op.nblocks * op.stride)
    tile_bytes: int = param(derive=lambda op: 4 * op.stride)
    output_elems: int = param(derive=lambda op: op.nblocks * 256)

    packed = In(packed_bytes, dtype=np.uint8, obj_shape=(tile_bytes,), depth=2)
    output = Out(output_elems, dtype=np.uint16, obj_shape=(1024,), depth=2)

    def validate(self):
        if self.variant not in ('scalar', 'grouped', 'vector', 'transfer'):
            raise ValueError('Expected scalar, grouped, vector or transfer variant')
        if self.weight_layout not in ('ggml66', 'soa74'):
            raise ValueError('Expected ggml66 or soa74 layout')
        if self.nblocks < 4 or self.nblocks % 4:
            raise ValueError('IQ2Decode requires a positive multiple of four blocks')

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p:
            raise ValueError('This P1 proof targets the AIE2P NPU')

    def reference(self, packed):
        if self.variant == 'transfer':
            return np.zeros(self.output_elems, np.uint16)
        decoder = decode_soa if self.weight_layout == 'soa74' else decode_ggml
        return bf16_bits(decoder(np.asarray(packed, np.uint8).tobytes()))

    def tolerance(self):
        return Tolerance.exact()

    def build(self):
        code = source(self.weight_layout, self.variant, target='aie')
        kernel = ExternalFunction('iq2_decode', source_string=code,
            arg_types=[self.packed.obj_type, self.output.obj_type],
            compile_flags=['-O2', '-fno-unroll-loops'],
            symbol_prefix='p1_iq2_' + hashlib.sha256(code.encode()).hexdigest()[:12],
            contract=KernelContract(roles=(KernelIn, KernelOut), reference=self.reference,
                                    tolerance=Tolerance.exact()))
        incoming = ObjectFifo(self.packed.obj_type, depth=2)
        outgoing = ObjectFifo(self.output.obj_type, depth=2)

        def core(input_fifo, output_fifo, decode):
            packed = input_fifo.acquire(1)
            output = output_fifo.acquire(1)
            decode(packed, output)
            input_fifo.release(1)
            output_fifo.release(1)

        worker = Worker(core, [incoming.cons(), outgoing.prod(), kernel], data_size=4096)
        self.packed.bind(incoming.prod())
        self.output.bind(outgoing.cons())
        return Built([worker])
