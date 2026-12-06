"""Whole SDK decode layer with explicit framed IQ2-Q and Q4NX fallback."""

import functools
import hashlib
from pathlib import Path
import numpy as np
from aie.iron import DispatchTime, Program, Runtime
from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE
from iron.operators.flm.layer.op import DecodeLayer
from iron.operators.flm.layer import design as sdk
import fastflow_sdk_compiler

from .fast import decoder_source
from .layer_frames import SCRATCH_BYTES
from .sources import ROOT


class _MixedArray(sdk._Array):
    def __post_init__(self):
        super().__post_init__()
        original = self.k_proj_main
        include = Path(fastflow_sdk_compiler.__file__).parent / 'include'
        directory = include / 'aie_kernels/flm_gemma4'
        code = decoder_source('unrolled66') + (ROOT / 'src/iq2/gemv_tile.cc').read_text()
        code += '\n' + (directory / 'decode_proj_main.cc').read_text()
        code += '\n' + (ROOT / 'src/iq2/layer_projection.cc').read_text()
        args = list(original.arg_types())
        args[3] = np.ndarray[(SCRATCH_BYTES,), np.dtype[np.uint8]]
        mixed = type(original)('proj_accumulate_mixed', source_string=code, arg_types=args,
            include_dirs=[*original.include_dirs, str(directory)], compile_flags=original.compile_flags,
            symbol_prefix='p35mix_' + hashlib.sha256(code.encode()).hexdigest()[:12])
        for name in ('proj_zero', 'proj_store', 'proj_pack'):
            setattr(mixed, name, mixed.object_file.bind(name, getattr(original, name).arg_types()))
        self.k_proj_main = mixed


def mixed_layer(dev, geometry, layer_type, *, context_len: DispatchTime[np.int32], max_l: DispatchTime[np.int32]):
    sizes = sdk.arg_sizes(geometry)
    shim, rtps, sync_locks = {}, {}, {}
    array = _MixedArray(geometry)
    rt = Runtime(functools.partial(sdk._sequence, geometry, rtps, sync_locks, layer_type, shim),
                 [np.ndarray[(sizes[name],), sdk._BF16] for name in ('x', 'proj', 'rms', 'rope_rms', 'kv')]
                 + [context_len, max_l, list(array.shim_fifos.values())])
    array.rt = rt
    shim.update(array.build()); rtps.update(array.rtps); sync_locks.update(array.sync_locks)
    return Program(dev, rt, workers=array.workers).resolve_program()


class IQ2DecodeLayer(DecodeLayer):
    def validate(self):
        super().validate()
        if self.geometry != FLM_GEMMA4_E2B_DECODE:
            raise ValueError('The framed IQ2 bridge is E2B-only')

    def exported_design(self):
        return functools.partial(mixed_layer, self.dev, self.geometry, self.layer_type)

    def reference(self, x, proj, rms, rope_rms, kv, context_len, max_l):
        from .layer_reference import reference
        return tuple(a.view(sdk.bfloat16) for a in reference(self.dims, x, proj, rms, rope_rms, kv, context_len, max_l))
