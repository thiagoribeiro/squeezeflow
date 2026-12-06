"""Compile GGML's original IQ2_XXS function as an independent C oracle.

The function and tables are unchanged extracted source. The adapter supplies
the block typedef, little-endian host check and IEEE FP16 conversion via the
host compiler's _Float16. This is not a build of the complete GGML library.
"""

import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

from .sources import ROOT, COMMIT, ggml_decoder_source, table_body
from .reference import blocks, GGML_BYTES


def build_oracle(directory=None):
    directory = directory or ROOT / 'artifacts/p1/oracle'
    directory.mkdir(parents=True, exist_ok=True)
    code = '''// GGML IQ2_XXS oracle. MIT; see GGML-LICENSE in this directory.
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error This oracle adapter requires a little-endian host
#endif
#define QK_K 256
#define GGML_RESTRICT __restrict
typedef struct { uint16_t d; uint16_t qs[32]; } block_iq2_xxs;
_Static_assert(sizeof(block_iq2_xxs) == 66, "IQ2_XXS block padding");
_Static_assert(sizeof(_Float16) == 2, "IEEE FP16 adapter required");
static float half_to_float(uint16_t bits) {
    _Float16 h; memcpy(&h, &bits, 2); return (float)h;
}
#define GGML_FP16_TO_FP32(x) half_to_float(x)
'''
    for dtype, name, size in [('uint8_t', 'kmask_iq2xs', 8), ('uint8_t', 'ksigns_iq2xs', 128),
                              ('uint64_t', 'iq2xxs_grid', 256)]:
        code += f'static const {dtype} {name}[{size}] = {{' + table_body(dtype, name, size) + '};\n'
    body = ggml_decoder_source()
    code += body
    code += '''
int iq2_oracle(const uint8_t *data, size_t bytes, float *out) {
    if (!bytes || bytes % 66 || bytes / 66 > INT32_MAX / 256) return 1;
    block_iq2_xxs *aligned = malloc(bytes);
    if (!aligned) return 2;
    memcpy(aligned, data, bytes);
    dequantize_row_iq2_xxs(aligned, out, (int64_t)(bytes / 66) * 256);
    free(aligned); return 0;
}
'''
    path, library = directory / 'oracle.c', directory / 'oracle.so'
    path.write_text(code)
    license_file = ROOT / 'artifacts/upstream-sources/llama.cpp/LICENSE'
    (directory / 'GGML-LICENSE').write_bytes(license_file.read_bytes())
    command = ['cc', '-std=gnu11', '-O2', '-fno-fast-math', '-ffp-contract=off',
               '-shared', '-fPIC', str(path), '-o', str(library)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    (directory / 'provenance.json').write_text(json.dumps({
        'ggml_commit': COMMIT, 'original_function_sha256': hashlib.sha256(body.encode()).hexdigest(),
        'generated_source_sha256': hashlib.sha256(code.encode()).hexdigest(),
        'command': command, 'fp16_adapter': 'IEEE _Float16; GGML function body and tables unchanged'}, indent=2) + '\n')
    return library


class Oracle:
    def __init__(self, library=None):
        self.library = ctypes.CDLL(str(library or build_oracle()))
        self.function = self.library.iq2_oracle
        self.function.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self.function.restype = ctypes.c_int

    def __call__(self, data):
        raw = blocks(data, GGML_BYTES)
        out = np.empty(raw.shape[0] * 256, dtype=np.float32)
        status = self.function(raw.ctypes.data, raw.nbytes, out.ctypes.data)
        if status:
            raise RuntimeError('GGML oracle adapter failed: ' + str(status))
        return out
