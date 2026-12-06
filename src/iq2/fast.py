"""Lossless 68-byte aligned records and two candidate decoder schedules."""

import ctypes
import hashlib
import subprocess
import numpy as np

from .fused import pack_iq2_tiles
from .gemv import validate_gemv
from .kernel_source import source
from .reference import blocks
from .sources import ROOT

DECODERS = ('vector', 'unrolled66', 'aligned68')


def decoder_stride(decoder):
    if decoder not in DECODERS:
        raise ValueError('Unknown IQ2 decoder')
    return 68 if decoder == 'aligned68' else 66


def align_records(raw, *, inverse=False):
    src = blocks(raw, 68 if inverse else 66)
    if inverse:
        if np.any(src[:, 2:4]):
            raise ValueError('Nonzero aligned-record padding')
        return np.ascontiguousarray(np.concatenate((src[:, :2], src[:, 4:]), axis=1)).tobytes()
    dest = np.zeros((len(src), 68), np.uint8)
    dest[:, :2], dest[:, 4:] = src[:, :2], src[:, 2:]
    return dest.tobytes()


def pack_gemv_weights(raw, k, n, decoder='vector', *, inverse=False):
    stride = decoder_stride(decoder)
    validate_gemv(k, n)
    data = np.frombuffer(raw, np.uint8) if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw)
    if data.dtype != np.uint8 or data.size != n * (k // 256) * (stride if inverse else 66):
        raise ValueError('Wrong IQ2 matrix payload')
    if stride == 66:
        return pack_iq2_tiles(data, k, n, inverse=inverse)
    if inverse:
        rows = data.reshape(n // 8, k // 256, 8, stride).transpose(0, 2, 1, 3)
        return np.frombuffer(align_records(np.ascontiguousarray(rows).tobytes(), inverse=True), np.uint8).copy()
    aligned = np.frombuffer(align_records(data.tobytes()), np.uint8)
    return np.ascontiguousarray(aligned.reshape(n // 8, 8, k // 256, stride).transpose(0, 2, 1, 3)).reshape(-1)


def decoder_source(decoder, *, target='aie'):
    stride = decoder_stride(decoder)
    base = source('ggml66', 'vector', target=target)
    if decoder == 'vector':
        return base
    old = (ROOT / 'src/iq2/kernel_grouped.cc').read_text()
    if not base.endswith(old):
        raise ValueError('Pinned decoder source composition changed')
    prefix = base[:-len(old)]
    return (prefix + f'\n#define IQ2_BLOCK_BYTES {stride}\n#define IQ2_FAST_ALIGNED {int(stride == 68)}\n'
            + (ROOT / 'src/iq2/kernel_fast.cc').read_text())


class HostFastDecoder:
    """Same candidate C++ parser, with host lane selection; not NPU execution."""
    def __init__(self, decoder):
        if decoder == 'vector':
            raise ValueError('Use HostKernel for the unchanged control')
        self.stride = decoder_stride(decoder)
        code = decoder_source(decoder, target='host')
        out = ROOT / 'artifacts/p3/decode/host-fast' / hashlib.sha256(code.encode()).hexdigest()[:16]
        out.mkdir(parents=True, exist_ok=True)
        cpp, library = out / 'decode.cc', out / 'decode.so'
        cpp.write_text(code)
        subprocess.run(['c++', '-std=c++17', '-O2', '-fno-unroll-loops', '-shared', '-fPIC', str(cpp), '-o', str(library)],
                       check=True, capture_output=True, text=True)
        self.library = ctypes.CDLL(str(library))
        self.function = self.library.iq2_decode
        self.function.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.function.restype = None

    def __call__(self, raw):
        data = blocks(raw, self.stride)
        if len(data) % 4:
            raise ValueError('The decoder requires groups of four blocks')
        output = np.empty(len(data) * 256, np.uint16)
        for i in range(0, len(data), 4):
            self.function(data.ctypes.data + i * self.stride, output.ctypes.data + i * 512)
        return output
