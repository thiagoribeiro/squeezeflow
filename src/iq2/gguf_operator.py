"""One NPU image decodes all quantized matrix formats of the pinned Gemma GGUF."""
import hashlib
import numpy as np
from aie.dialects._aie_enum_gen import AIEArch
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import ExternalFunction,In,ObjectFifo,Out,Worker,TaskGroup
from aie.iron.device import Tile
from aie.utils.compile.jit.params import param
from iron.common import Built,Operator
from .kernel_source import source
from .sources import ROOT


def decoder_source(target='aie'):
    return source('ggml66','vector',target=target)+(ROOT/'src/iq2/gguf_decode.cc').read_text()


class GGUFDecode(Operator):
    nblocks:int=param(default=4096)
    lanes:int=param(default=8,array=True)
    packed_bytes:int=param(derive=lambda op:op.nblocks*180)
    output_elems:int=param(derive=lambda op:op.nblocks*256)
    packed=In(packed_bytes,dtype=np.uint8,obj_shape=(720,),per=(lanes,),depth=2)
    output=Out(output_elems,dtype=np.uint16,obj_shape=(1024,),per=(lanes,),depth=2)
    def validate(self):
        if self.nblocks<32 or self.nblocks%32:raise ValueError('Decode batch must contain whole eight-core groups')
    def compatible(self):
        if self.dev.arch!=AIEArch.AIE2p or self.dev.cols<8:raise ValueError('Eight-column AIE2P required')
    def build(self):
        code=decoder_source()
        kernel=ExternalFunction('gguf_decode',source_string=code,
            arg_types=[self.packed.obj_type,self.output.obj_type],compile_flags=['-O2','-fno-unroll-loops'],
            symbol_prefix='p4_gguf_'+hashlib.sha256(code.encode()).hexdigest()[:12])
        def core(incoming,outgoing,decode):
            q=incoming.acquire(1);w=outgoing.acquire(1)
            decode(q,w);incoming.release(1);outgoing.release(1)
        ins=[];outs=[];workers=[]
        for lane in range(8):
            incoming=ObjectFifo(self.packed.obj_type,depth=2);outgoing=ObjectFifo(self.output.obj_type,depth=2)
            workers.append(Worker(core,[incoming.cons(),outgoing.prod(),kernel],tile=Tile(lane,2),data_size=4096))
            ins.append(incoming.prod());outs.append(outgoing.cons())
        self.packed.bind(ins);self.output.bind(outs)
        return Built(workers)
    def sequence(self,rt):
        group=TaskGroup()
        for lane in range(8):
            q=TensorAccessPattern((self.packed_bytes,),offset=lane*720,sizes=(self.nblocks//32,720),strides=(5760,1))
            w=TensorAccessPattern((self.output_elems,),offset=lane*1024,sizes=(self.nblocks//32,1024),strides=(8192,1))
            self.packed.fill(q,lane=lane,group=group,wait=True);self.output.drain(w,lane=lane,group=group,wait=True)
        group.finish()
