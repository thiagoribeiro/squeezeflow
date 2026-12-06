"""P7: aie_kernels overlay with the IQ2 planes projection kernel.

Every entry of the SDK's aie_kernels is linked, except
flm_gemma4/decode_proj_main.cc, which points to src/flm_iq2/decode_proj_main.cc.
use() points aie.utils.config at the overlay (call before building).
"""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
OVERLAY_ROOT = ROOT / 'artifacts/p7'
REPLACED = {'flm_gemma4/decode_proj_main.cc': ROOT / 'src/flm_iq2/decode_proj_main.cc',
            'flm_gemma4/decode_bf16_proj_helper.cc': ROOT / 'src/flm_iq2/decode_bf16_proj_helper.cc'}
ADDED = {'flm_gemma4/iq2p.h': ROOT / 'src/flm_iq2/iq2p.h'}


def digest(skip=()):
    import hashlib
    h = hashlib.sha256()
    for rel, path in sorted({**REPLACED, **ADDED}.items()):
        if rel in skip: continue
        h.update(rel.encode()); h.update(path.read_bytes())
    # The layer design is patched in-process (compact_layer.py); the build
    # cache does not see that, so it is part of the version too.
    h.update((ROOT / 'src/flm_iq2/compact_layer.py').read_bytes())
    return h.hexdigest()[:16]


def build():
    skip = set(filter(None, os.environ.get('P7_OVERLAY_SKIP', '').split(',')))
    # Content-addressed: the IRON object cache keys kernels by source path and
    # flags, not by content, so every kernel version needs its own path.
    OVERLAY = OVERLAY_ROOT / ('aie_kernels-' + digest(skip))
    from aie.utils import config
    source = Path(config.aie_kernels_dir())
    if OVERLAY_ROOT.resolve() in source.resolve().parents:
        raise RuntimeError('overlay already active')
    OVERLAY.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        link = OVERLAY / entry.name
        if entry.name == 'flm_gemma4':
            link.mkdir(exist_ok=True)
            for f in entry.iterdir():
                rel = 'flm_gemma4/' + f.name
                target = f if rel in skip else REPLACED.get(rel, f)
                l2 = link / f.name
                if l2.is_symlink() or l2.exists(): l2.unlink()
                if rel in REPLACED and rel not in skip:
                    # a copy: quoted includes resolve next to the real file
                    l2.write_bytes(target.read_bytes())
                else:
                    l2.symlink_to(target)
            for rel, target in ADDED.items():
                (OVERLAY / rel).write_bytes(target.read_bytes())
        elif not link.exists() and not link.is_symlink():
            link.symlink_to(entry)
    return OVERLAY


def cache_home(skip=None):
    """The build cache for this overlay version; set NPU_CACHE_HOME to it before importing aie."""
    if skip is None:
        skip = set(filter(None, os.environ.get('P7_OVERLAY_SKIP', '').split(',')))
    return OVERLAY_ROOT / 'npu-cache' / ('aie_kernels-' + digest(skip))


def buffer_arguments(operator, tensors):
    """Operator buffers in ABI order (as scripts/p2_npu.py, without its environment)."""
    import numpy as np
    arguments = []
    for operand in operator.buffers:
        tensor = tensors[operand.name]
        data = tensor.data
        if tuple(data.shape) != tuple(operand.host_shape) or np.dtype(data.dtype) != np.dtype(operand.host_dtype):
            raise ValueError(f'Buffer {operand.name} must have shape {operand.host_shape} and dtype '
                             f'{np.dtype(operand.host_dtype)}; received {data.shape}, {data.dtype}')
        arguments.append(tensor)
    return tuple(arguments)


def use():
    """Point IRON at the overlay and at a build cache of its own.

    The operator build cache does not key on the kernels directory, so a
    shared cache can hand back a layer built with the SDK's kernels. Call
    after importing scripts that set NPU_CACHE_HOME (e.g. p2_npu).
    """
    from aie.utils import config
    path = build()
    config.aie_kernels_dir = lambda: str(path)
    from aie.utils.compile import NPU_CACHE_HOME
    if Path(NPU_CACHE_HOME).resolve() != cache_home().resolve():
        raise RuntimeError('set NPU_CACHE_HOME=overlay.cache_home() before importing aie, got %s' % NPU_CACHE_HOME)
    return path
