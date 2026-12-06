"""IQ2 -> local BF16 -> BFP16, in GGUF's logical (N,K) row order.

The external BFP matrix is a temporary projection-contract bridge. Its
opaque nine-byte blocks are permuted for ProjectionGEMM on the host.
"""

import hashlib
import numpy as np
from aie.helpers.util import v8bfp16ebs8
from aie.iron import ExternalFunction, In, ObjectFifo, Out, Worker
from aie.utils import bfp
from aie.utils.compile.jit.params import param
from iron.common import Built, Operator
from aie.dialects._aie_enum_gen import AIEArch

from .operator import IQ2Decode
from .kernel_source import source
from .sources import ROOT


class IQ2ToBFP(IQ2Decode):
    weight_layout: str = param(default='ggml66', array=True)
    variant: str = param(default='vector', array=True)
    output_blocks: int = param(derive=lambda op: op.nblocks * 32)
    output = Out(output_blocks, dtype=v8bfp16ebs8, obj_shape=(128,), depth=2)

    def validate(self):
        super().validate()
        if self.weight_layout != 'ggml66' or self.variant != 'vector':
            raise ValueError('The P3 bridge requires vector decoding of original GGML66 blocks')

    def reference(self, packed):
        words = super().reference(packed)
        values = (words.astype(np.uint32) << 16).view(np.float32)
        return bfp.encode(values, rounding='floor')

    def build(self):
        decoded_type = np.ndarray[(1024,), np.dtype[np.uint16]]
        code = source(self.weight_layout, self.variant, target='aie')
        decode = ExternalFunction('iq2_decode', source_string=code,
            arg_types=[self.packed.obj_type, decoded_type],
            compile_flags=['-O2', '-fno-unroll-loops'],
            symbol_prefix='p3_decode_' + hashlib.sha256(code.encode()).hexdigest()[:12])
        packing = (ROOT / 'src/iq2/bfp_pack.cc').read_text()
        convert = ExternalFunction('iq2_bf16_to_bfp', source_string=packing,
            arg_types=[decoded_type, self.output.obj_type], compile_flags=['-O2'],
            symbol_prefix='p3_pack_' + hashlib.sha256(packing.encode()).hexdigest()[:12])
        incoming = ObjectFifo(self.packed.obj_type, depth=2)
        local = ObjectFifo(decoded_type, depth=2)
        outgoing = ObjectFifo(self.output.obj_type, depth=2)

        def producer(inputs, tiles, decode):
            data, tile = inputs.acquire(1), tiles.acquire(1)
            decode(data, tile)
            inputs.release(1)
            tiles.release(1)

        def consumer(tiles, outputs, convert):
            tile, packed = tiles.acquire(1), outputs.acquire(1)
            convert(tile, packed)
            tiles.release(1)
            outputs.release(1)

        workers = [Worker(producer, [incoming.cons(), local.prod(), decode], data_size=4096),
                   Worker(consumer, [local.cons(), outgoing.prod(), convert], data_size=1024)]
        self.packed.bind(incoming.prod())
        self.output.bind(outgoing.cons())
        return Built(workers)


class BFPEncode(Operator):
    """Independent native conversion check, with BF16 bit-pattern input."""
    words = In(1024, dtype=np.uint16, obj_shape=(1024,), depth=2)
    packed = Out(128, dtype=v8bfp16ebs8, obj_shape=(128,), depth=2)

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p:
            raise ValueError('BFP16 encoding requires AIE2P')

    def reference(self, words):
        values = (np.asarray(words, np.uint16).astype(np.uint32) << 16).view(np.float32)
        return bfp.encode(values, rounding='floor')

    def build(self):
        code = (ROOT / 'src/iq2/bfp_pack.cc').read_text()
        convert = ExternalFunction('iq2_bf16_to_bfp', source_string=code,
            arg_types=[self.words.obj_type, self.packed.obj_type], compile_flags=['-O2'],
            symbol_prefix='p3_pack_' + hashlib.sha256(code.encode()).hexdigest()[:12])
        incoming = ObjectFifo(self.words.obj_type, depth=2)
        outgoing = ObjectFifo(self.packed.obj_type, depth=2)

        def core(inputs, outputs, convert):
            words, packed = inputs.acquire(1), outputs.acquire(1)
            convert(words, packed)
            inputs.release(1)
            outputs.release(1)

        worker = Worker(core, [incoming.cons(), outgoing.prod(), convert], data_size=1024)
        self.words.bind(incoming.prod())
        self.packed.bind(outgoing.cons())
        return Built([worker])
