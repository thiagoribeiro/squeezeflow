#!/usr/bin/env python3
"""Whole-layer host smoke test for the framed IQ2-Q correctness bridge."""

import hashlib
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx', NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'), OPENBLAS_NUM_THREADS='2')
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE
from iron.operators.flm.layer.design import LayerDims, LayerType
from iron.operators.flm.layer import reference as sdk
from iq2.layer_frames import pack_layer_q, unpack_layer_q
from iq2.layer_checks import official_limits
from iq2.layer_reference import inputs, reference
from scripts.p3_decode_reference import fixtures


def main():
    out = ROOT / 'artifacts/p3/layer'
    out.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'hardware_dispatch': False, 'scope': 'synthetic_SWA_layer_with_real_Gemma_IQ2_Q'}
    try:
        raw = fixtures()[1][1]
        dims = LayerDims(FLM_GEMMA4_E2B_DECODE, LayerType.SWA)
        case, original = inputs(dims, 37, 1024, raw, seed=37)
        assert unpack_layer_q(case[1], dims) == raw
        wanted = reference(dims, *case, 37, 1024)
        stock = sdk.reference(dims, case[0], original, *case[2:], 37, 1024)
        np.testing.assert_array_equal(wanted[1], stock[1])
        if np.array_equal(wanted[0][:1536], stock[0][:1536]):
            raise AssertionError('Changing Q did not affect layer output; fixture is insensitive')
        zero = np.frombuffer(raw, np.uint8).copy().reshape(-1, 66); zero[:, :2] = 0
        zero_proj = pack_layer_q(case[1], zero.tobytes(), dims)
        z = reference(dims, case[0], zero_proj, *case[2:], 37, 1024)
        np.testing.assert_array_equal(z[1], wanted[1])
        if np.array_equal(z[0][:1536], wanted[0][:1536]):
            raise AssertionError('Zero-Q probe did not affect layer output')
        report.update(status='hybrid_layer_host_reference_pass', official_limits=official_limits(),
                      raw_Q_sha256=hashlib.sha256(raw).hexdigest(), context_len=37, frame_roundtrip_exact=True,
                      KV_unchanged_when_only_Q_changes=True, layer_output_sensitive_to_Q=True,
                      native_fused_correctness_proven=False)
        print('Framed IQ2 Q + synthetic SWA layer CPU reference: PASS', flush=True)
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        (out / 'host-reference.json').write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', out / 'host-reference.json', flush=True)


if __name__ == '__main__':
    main()
