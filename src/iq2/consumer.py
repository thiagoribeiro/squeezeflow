"""Independent host model and same-C++ check of the diagnostic consumer."""

import ctypes
import subprocess
import numpy as np
from .sources import ROOT


def signature(words):
    """Modulo-2^32 weighted sums in eight independent interleaved lanes."""
    words = np.asarray(words, dtype=np.uint16).reshape(-1)
    if not words.size or words.size % 1024:
        raise ValueError('The signature requires whole 1024-weight tiles')
    weighted = words.astype(np.uint32) * np.arange(1, words.size + 1, dtype=np.uint32)
    return weighted.reshape(-1, 8).sum(axis=0, dtype=np.uint32)


class HostConsumer:
    def __init__(self):
        directory = ROOT / 'artifacts/p2/host-kernel'
        directory.mkdir(parents=True, exist_ok=True)
        library = directory / 'consumer.so'
        subprocess.run(['c++', '-std=c++17', '-O2', '-shared', '-fPIC',
                        str(ROOT / 'src/iq2/consumer.cc'), '-o', str(library)],
                       check=True, capture_output=True, text=True)
        self.library = ctypes.CDLL(str(library))
        self.function = self.library.iq2_consume
        self.function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
        self.function.restype = None

    def __call__(self, words):
        words = np.ascontiguousarray(words, dtype=np.uint16).reshape(-1)
        if not words.size or words.size % 1024:
            raise ValueError('The consumer requires whole 1024-weight tiles')
        out = np.empty(8, np.uint32)
        for tile in range(words.size // 1024):
            self.function(words.ctypes.data + tile * 2048, out.ctypes.data, tile)
        return out
