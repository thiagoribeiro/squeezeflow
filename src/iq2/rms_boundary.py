"""Experimental RMS arithmetic diagnostic; the accepted layer stays unchanged."""
import functools
import hashlib
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
import fastflow_sdk_compiler
from aie.iron import DispatchTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.kernels import flm_gemma4
from aie.utils.compile.jit.params import param
from iron.common import Built, Operator
from iron.operators.flm.layer import design as sdk
from .layer_operator import IQ2DecodeLayer, _MixedArray

HEADER_SHA256 = '2324759442531dea392a117bd0f67f697700d4ed53fdcd2a80150a13bd886238'


def directory():
    return Path(fastflow_sdk_compiler.__file__).parent / 'include/aie_kernels/flm_gemma4'


def norm_header(variant):
    source = (directory() / 'rms_norm.h').read_text()
    if hashlib.sha256(source.encode()).hexdigest() != HEADER_SHA256:
        raise ValueError('SDK RMS header differs from the audited snapshot')
    if variant == 'sdk': return source
    if variant != 'expression': raise ValueError('Expected sdk or expression RMS variant')
    start = source.index('  const f32_acc xw = aie::mul(x, w);')
    ending = '  return aie::mac(acc, hi, s.hi).to_vector<bfloat16>();'
    stop = source.index(ending,start)+len(ending)
    # Restore the documented x*w -> fp32 product -> fp32 multiply expression.
    # No lookup for a particular activation, layer, index or weight value.
    replacement = '''  const auto one = aie::broadcast<bfloat16, f32_lanes>(1.0f);
  f32_acc scale = aie::mul(s.lo, one);
  scale = aie::mac(scale, s.mid, one);
  scale = aie::mac(scale, s.hi, one);
  const auto xw = aie::mul(x, w).to_vector<float>();
  return aie::mul(xw, scale.to_vector<float>()).to_vector<bfloat16>();'''
    return source[:start]+replacement+source[stop:]


def residual_kernel(variant):
    original = flm_gemma4.flm_gemma4_decode_rms_residual()
    code = (directory() / 'decode_rms_residual.cc').read_text().replace('#include "rms_norm.h"',norm_header(variant))
    kernel = type(original)('rms_begin',source_string=code,arg_types=original.arg_types(),
        include_dirs=[*original.include_dirs,str(directory())],compile_flags=original.compile_flags,
        symbol_prefix='p35rms_'+hashlib.sha256(code.encode()).hexdigest()[:12])
    for name in ('rms_middle','rms_finish'):
        setattr(kernel,name,kernel.object_file.bind(name,getattr(original,name).arg_types()))
    return kernel


class RMSProbe(Operator):
    variant: str = param(default='sdk',array=True)
    x = In(1536,dtype=bfloat16,obj_shape=(1536,),depth=1)
    weights = In(1536,dtype=bfloat16,obj_shape=(1536,),depth=1)
    output = Out(1552,dtype=bfloat16,obj_shape=(1552,),depth=1)

    def validate(self):
        if self.variant not in ('sdk','expression'): raise ValueError('Unknown RMS probe variant')

    def build(self):
        original = flm_gemma4.flm_gemma4_decode_rms_residual()
        code = norm_header(self.variant)+'''
extern "C" void rms_probe(bf16* x, bf16* weights, bf16* output) {
  aie::store_v(output, aie::zeros<bfloat16, 16>());
  rms_norm<1536>(output+16, x, weights);
  // Raw fp32 scale in the header; the normalized BF16 row starts at16.
  reinterpret_cast<float*>(output)[0] = rms_scale<1536>(x);
}
'''
        kernel = ExternalFunction('rms_probe',source_string=code,
            arg_types=[self.x.obj_type,self.weights.obj_type,self.output.obj_type],
            include_dirs=[*original.include_dirs,str(directory())],compile_flags=original.compile_flags,
            symbol_prefix='p35probe_'+hashlib.sha256(code.encode()).hexdigest()[:12])
        xf,wf,yf = [ObjectFifo(b.obj_type,depth=1) for b in (self.x,self.weights,self.output)]

        def core(x,w,y,function):
            function(x.acquire(1),w.acquire(1),y.acquire(1))
            x.release(1);w.release(1);y.release(1)

        worker = Worker(core,[xf.cons(),wf.cons(),yf.prod(),kernel],stack_size=4096)
        self.x.bind(xf.prod());self.weights.bind(wf.prod());self.output.bind(yf.cons())
        return Built([worker])


class _ExpressionArray(_MixedArray):
    def __post_init__(self):
        super().__post_init__()
        self.k_rms_residual = residual_kernel('expression')


def expression_layer(dev,geometry,layer_type,*,context_len: DispatchTime[np.int32],max_l: DispatchTime[np.int32]):
    sizes = sdk.arg_sizes(geometry)
    shim,rtps,locks = {},{},{}
    array = _ExpressionArray(geometry)
    rt = Runtime(functools.partial(sdk._sequence,geometry,rtps,locks,layer_type,shim),
                 [np.ndarray[(sizes[n],),sdk._BF16] for n in ('x','proj','rms','rope_rms','kv')]
                 +[context_len,max_l,list(array.shim_fifos.values())])
    array.rt=rt
    shim.update(array.build());rtps.update(array.rtps);locks.update(array.sync_locks)
    return Program(dev,rt,workers=array.workers).resolve_program()


class ExperimentalRMSLayer(IQ2DecodeLayer):
    def exported_design(self):
        return functools.partial(expression_layer,self.dev,self.geometry,self.layer_type)
