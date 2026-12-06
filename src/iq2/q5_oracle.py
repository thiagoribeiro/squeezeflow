"""Independent GGML Q5_K oracle, extracted unchanged from the pinned snapshot."""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import numpy as np
from .sources import ROOT,source


def function_body(name):
    text=source('ggml-quants.c')
    begin=text.index(name+'(')
    begin=text.rfind('\n',0,begin)+1
    opening=text.index('{',begin);depth=0
    for end in range(opening,len(text)):
        depth+=(text[end]=='{')-(text[end]=='}')
        if depth==0:return text[begin:end+1]+'\n'
    raise ValueError('Incomplete pinned GGML function')


class Q5Oracle:
    def __init__(self,directory=None):
        directory=Path(directory or ROOT/'artifacts/p4/q5-oracle');directory.mkdir(parents=True,exist_ok=True)
        code='''// GGML MIT source; see GGML-LICENSE.
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#define GGML_RESTRICT __restrict
static float half_float(uint16_t bits) {
  _Float16 value;memcpy(&value,&bits,2);return (float)value;
}
#define GGML_FP16_TO_FP32(x) half_float(x)
'''+function_body('get_scale_min_k4')+function_body('dequantize_row_q5_K')+'''
int oracle(const uint8_t* raw,size_t bytes,float* output) {
  if(!bytes || bytes%sizeof(block_q5_K) || bytes/176>INT32_MAX/256) return 1;
  block_q5_K* aligned=malloc(bytes);if(!aligned)return 2;
  memcpy(aligned,raw,bytes);
  dequantize_row_q5_K(aligned,output,(int64_t)(bytes/176)*256);
  free(aligned);return 0;
}
'''
        path=directory/'oracle.c';library=directory/'oracle.so'
        if not library.exists() or not path.exists() or path.read_text()!=code:
            path.write_text(code)
            subprocess.run(['cc','-std=gnu11','-O2','-fno-fast-math','-ffp-contract=off','-shared','-fPIC',
                            '-I',str(ROOT/'artifacts/upstream-sources/llama.cpp/ggml/src'),str(path),'-o',str(library)],check=True,capture_output=True)
            (directory/'GGML-LICENSE').write_bytes((ROOT/'artifacts/upstream-sources/llama.cpp/LICENSE').read_bytes())
        self.library=ctypes.CDLL(str(library));self.function=self.library.oracle
        self.function.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p];self.function.restype=ctypes.c_int
        self.source_sha256=hashlib.sha256(code.encode()).hexdigest()

    def __call__(self,raw):
        data=np.frombuffer(raw,np.uint8)
        if not data.size or data.size%176:raise ValueError('Invalid Q5_K blocks')
        output=np.empty(data.size//176*256,np.float32)
        if self.function(data.ctypes.data,data.size,output.ctypes.data):raise RuntimeError('GGML Q5 oracle failed')
        return output
