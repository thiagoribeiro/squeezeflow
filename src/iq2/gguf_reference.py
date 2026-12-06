"""Host decoder/oracle for the mixed-format NPU path, not model execution."""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import numpy as np
from .sources import ROOT
from .q5_oracle import function_body
from .oracle import Oracle
from .reference import bf16_bits

BYTES={16:66,10:84,12:144,13:176}


def records(kind,raw):
    size=BYTES[kind];data=np.frombuffer(raw,np.uint8)
    if not data.size or data.size%size:raise ValueError('Invalid quantized block bytes')
    n=data.size//size
    out=np.zeros(((n+3)//4*4,180),np.uint8)
    out[:,0]=kind;out[:n,4:4+size]=data.reshape(n,size)
    return out.reshape(-1)


class GGUFOracle:
    def __init__(self,directory=None):
        directory=Path(directory or ROOT/'artifacts/p4/full-model/oracle');directory.mkdir(parents=True,exist_ok=True)
        self.iq2=Oracle()
        code='''#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#define GGML_RESTRICT __restrict
static float half_float(uint16_t bits){_Float16 v;memcpy(&v,&bits,2);return (float)v;}
#define GGML_FP16_TO_FP32(x) half_float(x)
'''+function_body('get_scale_min_k4')
        for name in ['q2_K','q4_K','q5_K']:code+=function_body('dequantize_row_'+name)
        code+='''
int oracle(unsigned kind,const uint8_t* data,size_t bytes,float* out){
 size_t width=kind==10?84:kind==12?144:kind==13?176:0;
 if(!width || !bytes || bytes%width)return 1;
 void* aligned=malloc(bytes);if(!aligned)return 2;memcpy(aligned,data,bytes);
 int64_t count=(int64_t)(bytes/width)*256;
 if(kind==10)dequantize_row_q2_K(aligned,out,count);
 else if(kind==12)dequantize_row_q4_K(aligned,out,count);
 else dequantize_row_q5_K(aligned,out,count);
 free(aligned);return 0;
}
'''
        cpp=directory/'oracle.c';library=directory/'oracle.so';cpp.write_text(code)
        subprocess.run(['cc','-O2','-std=gnu11','-shared','-fPIC','-ffp-contract=off','-fno-fast-math',
                        '-I',str(ROOT/'artifacts/upstream-sources/llama.cpp/ggml/src'),str(cpp),'-o',str(library)],check=True,capture_output=True)
        (directory/'GGML-LICENSE').write_bytes((ROOT/'artifacts/upstream-sources/llama.cpp/LICENSE').read_bytes())
        self.library=ctypes.CDLL(str(library));self.f=self.library.oracle
        self.f.argtypes=[ctypes.c_uint,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p];self.f.restype=ctypes.c_int
    def __call__(self,kind,raw):
        if kind==16:return bf16_bits(self.iq2(raw))
        data=np.frombuffer(raw,np.uint8)
        if not data.size or data.size%BYTES[kind]:raise ValueError('Invalid block data')
        out=np.empty(data.size//BYTES[kind]*256,np.float32)
        if self.f(kind,data.ctypes.data,data.size,out.ctypes.data):raise ValueError('GGML oracle rejected blocks')
        return bf16_bits(out)


class HostGGUFDecode:
    def __init__(self,directory=None):
        from .gguf_operator import decoder_source
        directory=Path(directory or ROOT/'artifacts/p4/full-model/host');directory.mkdir(parents=True,exist_ok=True)
        code=decoder_source('host');cpp=directory/'decode.cc';library=directory/'decode.so';cpp.write_text(code)
        subprocess.run(['c++','-std=c++17','-O2','-ffp-contract=off','-shared','-fPIC',str(cpp),'-o',str(library)],check=True,capture_output=True)
        self.library=ctypes.CDLL(str(library));self.f=self.library.gguf_decode
        self.f.argtypes=[ctypes.c_void_p,ctypes.c_void_p];self.f.restype=None
        self.source_sha256=hashlib.sha256(code.encode()).hexdigest()
    def __call__(self,packed):
        data=np.ascontiguousarray(packed,dtype=np.uint8).reshape(-1)
        if not data.size or data.size%720:raise ValueError('Expected groups of four GGUF records')
        out=np.empty(data.size//180*256,np.uint16)
        for offset in range(0,data.size,720):self.f(data.ctypes.data+offset,out.ctypes.data+offset//180*512)
        return out
