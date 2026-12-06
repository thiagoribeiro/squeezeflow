"""Cache A on one memory tile and replay it to the validated eight-core MAC."""

import hashlib
import numpy as np
from aie.dialects._aie_enum_gen import AIEArch, DMAChannelDir
from aie.dialects.aie import T
from aie.helpers.util import v8bfp16ebs8
from aie.extras.dialects import arith
from aie.iron import (Acquire, Bd, Buffer, DmaChannel, ExternalFunction, Flow, In, Lock,
                      ObjectFifo, Out, Release, TaskGroup, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.utils.compile.jit.params import param
from iron.common import Built, Operator

from .kernel_source import source
from .sources import ROOT
from .cached import cached_taps, validate_cached, fill_parts, replay_parts


class IQ2CachedProjection(Operator):
    M: int = param(array=True)
    K: int = param(array=True)
    N: int = param(array=True)
    rows: int = param(default=256, array=True)
    mode: str = param(default='full', array=True)
    lanes: int = param(default=8, array=True)
    a_words: int = param(derive=lambda op: op.M * op.K)
    c_words: int = param(derive=lambda op: op.rows * 8)
    q_bytes: int = param(derive=lambda op: op.N * (op.K // 256) * 66)
    A = In(M, K, dtype=np.uint16, obj_shape=(a_words,), depth=1)
    packed = In(q_bytes, dtype=np.uint8, obj_shape=(528,), per=(lanes,), depth=2)
    C = Out(M, N, dtype=np.uint16, obj_shape=(c_words,), per=(lanes,), depth=2)

    def validate(self):
        validate_cached(self.M, self.K, self.N, self.rows, self.mode)
        if self.lanes != 8:
            raise ValueError('The cache experiment fixes eight cores')

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p or self.dev.cols < 8:
            raise ValueError('Requires eight-column AIE2P')

    def build(self):
        a_slice_type = np.ndarray[(self.rows * 32,), np.dtype[np.uint16]]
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
            [a_slice_type, bfp_type, state_type, self.C.obj_type, np.int32, np.int32, np.int32])
            if self.mode in ('full', 'mac_only') else None)
        zero_output = (owner if self.mode == 'transfer' else owner.object_file.bind('iq2_zero_output', [self.C.obj_type])
                       if self.mode == 'decode_pack' else None)
        zero_bfp = owner if self.mode == 'mac_only' else None
        n_rounds, m_tiles, k_blocks = self.N // 64, self.M // self.rows, self.K // 256
        mode = self.mode
        memtile, shim = Tile(0, 1), Tile(0, 0)
        core_tiles = [Tile(lane, 2) for lane in range(8)]
        cache = Buffer(self.A.obj_type, tile=memtile, name='activation_cache')
        # Fill needs all credits, each replay returns one. Therefore no
        # overwrite is possible until all N rounds have finished reading A.
        writable = Lock(memtile, init=n_rounds, name='cache_writable')
        readable = Lock(memtile, init=0, name='cache_readable')
        incoming, broadcast = Flow(shim, memtile), Flow(memtile, core_tiles)
        objects = [cache, writable, readable, incoming, broadcast]
        fills, replays = fill_parts(self.M, self.K), replay_parts(self.M, self.K)
        fill_progress = [Lock(memtile, init=0) for _ in fills[:-1]]
        replay_progress = [Lock(memtile, init=0) for _ in replays[:-1]]
        objects += fill_progress + replay_progress
        objects += [TileDma(memtile, [
            DmaChannel(DMAChannelDir.S2MM, incoming.endpoint(memtile), [
                Bd(cache, tap=tap,
                   acquires=[Acquire(writable, n_rounds) if i == 0 else Acquire(fill_progress[i - 1])],
                   releases=[Release(readable, n_rounds) if i == len(fills) - 1 else Release(fill_progress[i])])
                for i, tap in enumerate(fills)]),
            DmaChannel(DMAChannelDir.MM2S, broadcast.endpoint(memtile), [
                Bd(cache, tap=tap,
                   acquires=[Acquire(readable) if i == 0 else Acquire(replay_progress[i - 1])],
                   releases=[Release(writable) if i == len(replays) - 1 else Release(replay_progress[i])])
                for i, tap in enumerate(replays)])])]
        q_handles, c_handles, workers = [], [], []

        def core(a_bufs, a_prod, a_cons, q_fifo, c_fifo, weights, blocked, state, decode, mac, zero_output, zero_bfp):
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
                        for pair in range_(4):
                            # Two physical buffers, in deterministic order. Every
                            # K256 block consumes eight K32 slices, so each call
                            # ends with both ring slots in the same phase.
                            for slot in range(2):
                                a_cons[slot].acquire()
                                if mode in ('full', 'mac_only'):
                                    kb32 = arith.index_cast(kb, to=T.i32())
                                    s32 = arith.index_cast(pair, to=T.i32()) * 2 + slot
                                    first = arith.extui(T.i32(), (kb32 == 0) & (s32 == 0))
                                    last = arith.extui(T.i32(), (kb32 == k_blocks - 1) & (s32 == 7))
                                    mac(a_bufs[slot], blocked, state, output, s32 * 32, first, last)
                                a_prod[slot].release()
                    c_fifo.release(1)

        for lane in range(8):
            q_fifo = ObjectFifo(self.packed.obj_type, depth=2)
            c_fifo = ObjectFifo(self.C.obj_type, depth=2)
            weights, blocked, state = Buffer(weights_type), Buffer(bfp_type), Buffer(state_type)
            tile = core_tiles[lane]
            a_bufs = [Buffer(a_slice_type, tile=tile) for _ in range(2)]
            a_prod = [Lock(tile, init=1) for _ in range(2)]
            a_cons = [Lock(tile, init=0) for _ in range(2)]
            objects += [*a_bufs, *a_prod, *a_cons, TileDma(tile, [
                DmaChannel(DMAChannelDir.S2MM, broadcast.endpoint(tile), [
                    Bd(buf, acquires=[Acquire(a_prod[i])], releases=[Release(a_cons[i])])
                    for i, buf in enumerate(a_bufs)])])]
            workers.append(Worker(core, [a_bufs, a_prod, a_cons, q_fifo.cons(), c_fifo.prod(), weights, blocked, state,
                                         decode, mac, zero_output, zero_bfp], tile=tile,
                                  data_size=4096, dynamic_objfifo_lowering=True))
            q_handles.append(q_fifo.prod())
            c_handles.append(c_fifo.cons())
        self.A.bind(incoming)
        self.packed.bind(q_handles)
        self.C.bind(c_handles)
        return Built(workers + objects)

    def sequence(self, rt):
        group = TaskGroup()
        for lane in range(8):
            a, q, c = cached_taps(self.M, self.K, self.N, lane, self.rows)
            self.packed.fill(q, lane=lane, group=group, wait=True)
            self.C.drain(c, lane=lane, group=group, wait=True)
        self.A.fill(a, group=group, wait=True)
        group.finish()
