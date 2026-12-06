"""Use the audited engine GEMM for both compilation and control-weight packing."""

import hashlib
import importlib.util
from pathlib import Path

from .prefill_package import M, K, N

SOURCE = Path(__file__).resolve().parents[2] / 'artifacts/upstream-sources/FastFlow-SDK/examples/iron/gemma4_gemm_dequant/build.py'


def engine_control_gemm():
    spec = importlib.util.spec_from_file_location('p3_official_control_build', SOURCE)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    return official.gemm(M, K, N, False)


def control_contract():
    resolved = engine_control_gemm().resolved()
    return {'factory_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            'M': M, 'K': K, 'N': N,
            **{key: getattr(resolved, key) for key in ('tile_n', 'k_tile', 'ct_k', 'bfp16_b', 'rounding')},
            'precision': str(resolved.precision)}


def validate_control_contract(manifest):
    if manifest.get('reference_control') != control_contract():
        raise ValueError('Reference BFP layout/factory is stale; run scripts/p3_prefill_prepare.py')
