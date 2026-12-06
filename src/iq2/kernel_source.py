"""Compose kernel source with pinned GGML tables, including them in its cache key."""

import ctypes
from pathlib import Path
import subprocess
import numpy as np

from .reference import codebooks, blocks
from .sources import ROOT


VARIANTS = ('scalar', 'grouped', 'vector', 'transfer')


def source(layout, variant='scalar', *, target='host'):
    if layout not in ('ggml66', 'soa74'):
        raise ValueError('Unknown IQ2 layout: ' + layout)
    if variant not in VARIANTS or target not in ('host', 'aie'):
        raise ValueError('Unknown kernel variant or target')
    grid, signs = codebooks()
    license_text = (ROOT / 'artifacts/upstream-sources/llama.cpp/LICENSE').read_text()
    code = '/* GGML tables: ' + license_text + '*/\n#include <stdint.h>\n'
    code += '#define IQ2_LAYOUT_SOA ' + str(int(layout == 'soa74')) + '\n'
    for name, values in [('IQ2_GRID', grid.reshape(-1)), ('IQ2_SIGNS', signs)]:
        code += f'alignas(32) static const uint8_t {name}[{len(values)}] = {{' + ','.join(map(str, values.tolist())) + '};\n'
    if variant == 'scalar':
        return code + (ROOT / 'src/iq2/kernel.cc').read_text()
    code += '#define IQ2_VECTOR_AIE ' + str(int(variant in ('vector', 'transfer') and target == 'aie')) + '\n'
    code += '#define IQ2_USE_MASKS ' + str(int(variant == 'vector')) + '\n'
    if variant == 'vector':
        # Lossless encoding of the pinned codebook: two eight-bit masks per
        # entry. The remaining positions have magnitude 43. Input weights and
        # their quantization are unchanged.
        shifts = np.arange(8, dtype=np.uint16)
        mask8 = ((grid == 8).astype(np.uint16) << shifts).sum(axis=1, dtype=np.uint16)
        mask25 = ((grid == 25).astype(np.uint16) << shifts).sum(axis=1, dtype=np.uint16)
        masks = (mask8 | (mask25 << 8)).tolist()
        code += 'alignas(32) static const uint16_t IQ2_MASKS[256] = {' + ','.join(map(str, masks)) + '};\n'
    filename = 'kernel_control.cc' if variant == 'transfer' else 'kernel_grouped.cc'
    return code + (ROOT / 'src/iq2' / filename).read_text()


class HostKernel:
    """Compile the same C++ core on the host; no NPU execution is implied."""

    def __init__(self, layout, variant='scalar'):
        self.stride = 74 if layout == 'soa74' else 66
        directory = ROOT / ('artifacts/p1/host-kernel' if variant == 'scalar' else 'artifacts/p2/host-kernel')
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (layout + ('' if variant == 'scalar' else '-' + variant) + '.cc')
        path.write_text(source(layout, variant))
        library = path.with_suffix('.so')
        subprocess.run(['c++', '-std=c++17', '-O2', '-shared', '-fPIC', str(path), '-o', str(library)],
                       check=True, capture_output=True, text=True)
        self.library = ctypes.CDLL(str(library))
        self.function = self.library.iq2_decode
        self.function.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.function.restype = None

    def __call__(self, data):
        raw = blocks(data, self.stride)
        if raw.shape[0] % 4:
            raise ValueError('The kernel consumes four blocks per tile')
        output = np.empty(raw.shape[0] * 256, np.uint16)
        for start in range(0, raw.shape[0], 4):
            self.function(raw.ctypes.data + start * self.stride, output.ctypes.data + start * 256 * 2)
        return output
