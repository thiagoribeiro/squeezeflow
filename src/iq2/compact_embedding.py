"""Host checks for the exact decoder used by the engine embedding adapter."""
import ctypes
from pathlib import Path
import subprocess
import numpy as np
from .sources import ROOT


class CompactEmbeddingProbe:
    def __init__(self,directory=None):
        import fastflow_sdk_fastflowlm as flm
        directory=Path(directory or ROOT/'artifacts/p4/embedding-host');directory.mkdir(parents=True,exist_ok=True)
        library=directory/'q5-probe.so'
        # Match the engine's fast-math setting to catch rounding drift.
        subprocess.run(['c++','-std=c++20','-O3','-ffast-math','-shared','-fPIC',
                        '-I',str(ROOT/'src/compat'),'-I',str(flm.gemma4e_root()/'src/include'),
                        str(ROOT/'src/compat/p4_q5_probe.cpp'),'-o',str(library)],check=True,capture_output=True)
        self.library=ctypes.CDLL(str(library))
        self.decode=self.library.p4_q5_decode;self.embedding=self.library.p4_q5_embedding
        self.decode.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p]
        self.embedding.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_float]
        self.decode.restype=self.embedding.restype=ctypes.c_int

    def __call__(self,raw,scale=None):
        data=np.frombuffer(raw,np.uint8)
        if not data.size or data.size%176:raise ValueError('Invalid Q5_K blocks')
        out=np.empty(data.size//176*256,np.float32 if scale is None else np.uint16)
        args=[data.ctypes.data,data.nbytes,out.ctypes.data]
        function=self.decode if scale is None else self.embedding
        if scale is not None:args.append(scale)
        if function(*args):raise ValueError('Compact embedding decoder rejected input')
        return out
