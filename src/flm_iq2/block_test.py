"""P7: one core runs iq2p::accumulate2 on single compact blocks (two objects,
c starts at zero), to check the kernel's arithmetic against pack.accumulate
bit for bit. IQ2_XXS and Q2_K blocks run the one-object code on the first object."""
import hashlib
import sys
from pathlib import Path
import numpy as np
from aie.dialects._aie_enum_gen import AIEArch
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import ExternalFunction, In, ObjectFifo, Out, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.utils.compile.jit.params import param
from iron.common import Built, Operator
import fastflow_sdk_compiler
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
PAIR = 2 * 3584  # two compact objects (src/flm_iq2/compact.py)
SOURCE = '''#include <aie_api/aie.hpp>
#include "iq2p.h"
extern "C" void p7_block(const uint8_t *blk, const bfloat16 *x, float *y) {
  for (int i = 0; i < 32; ++i) y[i] = 0.0f;
  iq2p::accumulate2(blk, blk + iq2p::BLOCK, x, y);
}
'''


def source_sha():
    return hashlib.sha256((SOURCE + (HERE / 'iq2p.h').read_text()).encode()).hexdigest()[:16]


class BlockTest(Operator):
    nblocks: int = param(default=64)
    sha: str = param(derive=lambda op: source_sha() + __import__('os').environ.get('P7_EMU', ''), array=True)
    b_bytes: int = param(derive=lambda op: op.nblocks * PAIR)
    x_words: int = param(derive=lambda op: op.nblocks * 256)
    y_words: int = param(derive=lambda op: op.nblocks * 32)
    blocks = In(b_bytes, dtype=np.uint8, obj_shape=(PAIR,), depth=2)
    x = In(x_words, dtype=np.uint16, obj_shape=(256,), depth=2)
    y = Out(y_words, dtype=np.float32, obj_shape=(32,), depth=2)

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p:
            raise ValueError('Requires AIE2P')

    def build(self):
        include = Path(fastflow_sdk_compiler.__file__).parent / 'include'
        fn = ExternalFunction('p7_block', source_string=SOURCE,
                              arg_types=[self.blocks.obj_type, self.x.obj_type, self.y.obj_type],
                              compile_flags=['-O2', '-I' + str(include), '-I' + str(HERE)] + (['-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16'] if __import__('os').environ.get('P7_EMU') else []),
                              symbol_prefix='p7b_%s_' % self.sha)
        bf, xf, yf = (ObjectFifo(t.obj_type, depth=2) for t in (self.blocks, self.x, self.y))

        def core(b, x, y, fn):
            for _ in range_(sys.maxsize):
                bb = b.acquire(1); xx = x.acquire(1); yy = y.acquire(1)
                fn(bb, xx, yy)
                b.release(1); x.release(1); y.release(1)

        w = Worker(core, [bf.cons(), xf.cons(), yf.prod(), fn], tile=Tile(0, 2), stack_size=4096,
                   dynamic_objfifo_lowering=True)
        self.blocks.bind(bf.prod()); self.x.bind(xf.prod()); self.y.bind(yf.cons())
        return Built([w])

    def sequence(self, rt):
        group = TaskGroup()
        self.blocks.fill(TensorAccessPattern((self.nblocks * PAIR,), offset=0, sizes=(1, self.nblocks * PAIR), strides=(0, 1)), group=group, wait=True)
        self.x.fill(TensorAccessPattern((self.nblocks * 256,), offset=0, sizes=(1, self.nblocks * 256), strides=(0, 1)), group=group, wait=True)
        self.y.drain(TensorAccessPattern((self.nblocks * 32,), offset=0, sizes=(1, self.nblocks * 32), strides=(0, 1)), group=group, wait=True)
        group.finish()


class ProjKernelTest(Operator):
    """The layer's own proj kernel object (flm_gemma4_decode_proj_main through the
    overlay) on one core: zero, accumulate nb_c blocks, store (bf16), per output band."""
    bands: int = param(default=8, array=True)
    nb_c: int = param(default=6, array=True)
    sha: str = param(derive=lambda op: source_sha() + 'flm', array=True)
    b_bytes: int = param(derive=lambda op: op.bands * op.nb_c * 5120)
    b_words: int = param(derive=lambda op: op.bands * op.nb_c * 2560)
    x_words: int = param(derive=lambda op: op.nb_c * 256)
    y_words: int = param(derive=lambda op: op.bands * 32)
    blocks = In(b_words, dtype=bfloat16, obj_shape=(2560,), depth=2)
    x = In(x_words, dtype=bfloat16, obj_shape=(256,), depth=2)
    y = Out(y_words, dtype=bfloat16, obj_shape=(32,), depth=2)

    def compatible(self):
        if self.dev.arch != AIEArch.AIE2p:
            raise ValueError('Requires AIE2P')

    def build(self):
        from aie.iron import Buffer
        from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE, flm_gemma4
        from ml_dtypes import bfloat16
        k = flm_gemma4.flm_gemma4_decode_proj_main(geometry=FLM_GEMMA4_E2B_DECODE)
        acc_t = np.ndarray[(32,), np.dtype[np.float32]]
        sums_t = k.arg_types()[3]
        bf, xf, yf = (ObjectFifo(t.obj_type, depth=2) for t in (self.blocks, self.x, self.y))
        bands, nb_c = self.bands, self.nb_c

        def core(b, x, y, acc, sums, zero, mac, store):
            for _ in range_(sys.maxsize):
                for i in range_(bands):
                    zero(acc)
                    for j in range_(nb_c):
                        bb = b.acquire(1); xx = x.acquire(1)
                        mac(bb, xx, acc, sums, i, j)
                        b.release(1); x.release(1)
                    yy = y.acquire(1)
                    store(yy, acc)
                    y.release(1)

        w = Worker(core, [bf.cons(), xf.cons(), yf.prod(), Buffer(acc_t), Buffer(sums_t), k.proj_zero, k, k.proj_store],
                   tile=Tile(0, 2), stack_size=10 * 1024, dynamic_objfifo_lowering=True)
        self.blocks.bind(bf.prod()); self.x.bind(xf.prod()); self.y.bind(yf.cons())
        return Built([w])

    def sequence(self, rt):
        group = TaskGroup()
        self.blocks.fill(TensorAccessPattern((self.b_words,), offset=0, sizes=(1, self.b_words), strides=(0, 1)), group=group, wait=True)
        self.x.fill(TensorAccessPattern((self.x_words,), offset=0, sizes=(self.bands, self.x_words), strides=(0, 1)), group=group, wait=True)
        self.y.drain(TensorAccessPattern((self.y_words,), offset=0, sizes=(1, self.y_words), strides=(0, 1)), group=group, wait=True)
        group.finish()


MAC_SOURCE = '''#include <aie_api/aie.hpp>
// record: c0 float[32], a bf16[32], b bf16[32] (256 bytes) -> c0 + a*b, and the
// bf16 floor narrowing of c0, (c0 - hi) narrowing, as float[96]
extern "C" void p7_mac(const uint8_t *rec, float *out) {
  aie::accum<accfloat, 32> c;
  c.from_vector(aie::load_v<32>(reinterpret_cast<const float *>(rec)));
  const aie::vector<bfloat16, 32> a = aie::load_v<32>(reinterpret_cast<const bfloat16 *>(rec + 128));
  const aie::vector<bfloat16, 32> b = aie::load_v<32>(reinterpret_cast<const bfloat16 *>(rec + 192));
  aie::accum<accfloat, 32> r = aie::mac(c, a, b);
  aie::store_v(out, r.template to_vector<float>());
  aie::vector<bfloat16, 32> hi = c.template to_vector<bfloat16>();
  aie::accum<accfloat, 32> rem = aie::msc(c, hi, aie::broadcast<bfloat16, 32>(bfloat16(1.0f)));
  aie::store_v(out + 32, aie::accum<accfloat, 32>(hi).template to_vector<float>());
  aie::store_v(out + 64, rem.template to_vector<float>());
}
'''


class MacTest(Operator):
    n: int = param(default=256, array=True)
    r_bytes: int = param(derive=lambda op: op.n * 256)
    o_words: int = param(derive=lambda op: op.n * 96)
    rec = In(r_bytes, dtype=np.uint8, obj_shape=(256,), depth=2)
    out = Out(o_words, dtype=np.float32, obj_shape=(96,), depth=2)

    def build(self):
        include = Path(fastflow_sdk_compiler.__file__).parent / 'include'
        fn = ExternalFunction('p7_mac', source_string=MAC_SOURCE, arg_types=[self.rec.obj_type, self.out.obj_type],
                              compile_flags=['-O2', '-I' + str(include)], symbol_prefix='p7m_')
        rf, of = ObjectFifo(self.rec.obj_type, depth=2), ObjectFifo(self.out.obj_type, depth=2)

        def core(r, o, fn):
            for _ in range_(sys.maxsize):
                rr = r.acquire(1); oo = o.acquire(1)
                fn(rr, oo)
                r.release(1); o.release(1)
        w = Worker(core, [rf.cons(), of.prod(), fn], tile=Tile(0, 2), stack_size=2048, dynamic_objfifo_lowering=True)
        self.rec.bind(rf.prod()); self.out.bind(of.cons())
        return Built([w])

    def sequence(self, rt):
        group = TaskGroup()
        self.rec.fill(TensorAccessPattern((self.r_bytes,), offset=0, sizes=(1, self.r_bytes), strides=(0, 1)), group=group, wait=True)
        self.out.drain(TensorAccessPattern((self.o_words,), offset=0, sizes=(1, self.o_words), strides=(0, 1)), group=group, wait=True)
        group.finish()
