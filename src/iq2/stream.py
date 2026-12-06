"""Decode -> local FIFO -> diagnostic consumer; only 32 external output bytes."""

import hashlib
import numpy as np
from aie.extras.dialects import arith
from aie.iron import ExternalFunction, ObjectFifo, Out, Worker
from aie.dialects.aie import T
from aie.iron.controlflow import range_
from aie.utils.compile.jit.params import param
from iron.common import Built

from .operator import IQ2Decode
from .kernel_source import source
from .sources import ROOT
from .consumer import signature


class IQ2Stream(IQ2Decode):
    nblocks: int = param(array=True)
    output_elems: int = param(derive=lambda op: 8)
    # Override the inherited output with a fixed-size signature.
    output = Out(8, dtype=np.uint32, obj_shape=(8,), depth=2)

    def reference(self, packed):
        # IQ2Decode.reference uses output_elems only for the transfer control,
        # which this diagnostic intentionally disallows.
        return signature(super().reference(packed))

    def validate(self):
        super().validate()
        if self.variant == 'transfer':
            raise ValueError('Stream diagnostic requires a real decoder')

    def build(self):
        decoded_type = np.ndarray[(1024,), np.dtype[np.uint16]]
        code = source(self.weight_layout, self.variant, target='aie')
        decode = ExternalFunction('iq2_decode', source_string=code,
            arg_types=[self.packed.obj_type, decoded_type],
            compile_flags=['-O2', '-fno-unroll-loops'],
            symbol_prefix='p2_stream_' + hashlib.sha256(code.encode()).hexdigest()[:12])
        consumer_code = (ROOT / 'src/iq2/consumer.cc').read_text()
        consume = ExternalFunction('iq2_consume', source_string=consumer_code,
            arg_types=[decoded_type, self.output.obj_type, np.int32],
            compile_flags=['-O2'],
            symbol_prefix='p2_sink_' + hashlib.sha256(consumer_code.encode()).hexdigest()[:12])
        incoming = ObjectFifo(self.packed.obj_type, depth=2)
        local = ObjectFifo(decoded_type, depth=2)
        outgoing = ObjectFifo(self.output.obj_type, depth=2)

        def producer(inputs, tiles, decode):
            packed = inputs.acquire(1)
            tile = tiles.acquire(1)
            decode(packed, tile)
            inputs.release(1)
            tiles.release(1)

        ntiles = self.nblocks // 4

        def consumer(tiles, summaries, consume):
            summary = summaries.acquire(1)
            for tile_index in range_(ntiles):
                tile = tiles.acquire(1)
                consume(tile, summary, arith.index_cast(tile_index, to=T.i32()))
                tiles.release(1)
            summaries.release(1)

        workers = [Worker(producer, [incoming.cons(), local.prod(), decode], data_size=4096),
                   Worker(consumer, [local.cons(), outgoing.prod(), consume], data_size=1024)]
        self.packed.bind(incoming.prod())
        self.output.bind(outgoing.cons())
        return Built(workers)
