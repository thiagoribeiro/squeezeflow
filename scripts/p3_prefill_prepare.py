#!/usr/bin/env python3
"""Fetch one Gemma IQ2 tensor and prepare the native sidecar and its exact control."""

import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ['NPU_RUNTIME'] = 'hrx'
os.environ['NPU_CACHE_HOME'] = str(ROOT / 'artifacts/npu-cache')
os.environ['OPENBLAS_NUM_THREADS'] = '2'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from iq2.gguf_fixture import HttpRanges, extract
from iq2.prefill_package import (K, N, URL, REPO, COMMIT, GGUF_TENSOR, METADATA,
                                 package_bytes, inspect_package)
from iq2.oracle import Oracle
from iq2.prefill_control import engine_control_gemm, control_contract
from scripts.p3_reference import weights_from_ggml
from aie.utils import set_current_device
from aie.iron.device import NPU2


def main():
    out = ROOT / 'artifacts/p3/prefill/weights'
    out.mkdir(parents=True, exist_ok=True)
    raw_path, meta_path = out / 'gguf-iq2.bin', out / 'provenance.json'
    if raw_path.is_file() and meta_path.is_file():
        raw, metadata = raw_path.read_bytes(), json.loads(meta_path.read_text())
    else:
        print('Fetching only the pinned Gemma Q tensor with HTTP ranges:', URL, flush=True)
        class ProgressRanges(HttpRanges):
            last_update = 0.0

            def read(self, count):
                result = super().read(count)
                if time.monotonic() - self.last_update > 5:
                    print(f'HTTP ranges fetched: {self.downloaded / 1024**2:.2f} MiB (metadata + selected tensor)', flush=True)
                    self.last_update = time.monotonic()
                return result

        reader = ProgressRanges(URL)
        raw, metadata = extract(reader, tensor_name=GGUF_TENSOR, whole_tensor=True, required_metadata=METADATA)
        metadata.update(source=URL, repository=REPO, commit=COMMIT, remote_size=reader.size,
                        downloaded_bytes=reader.downloaded, whole_file_hash_verified=False,
                        hash_scope='Only the selected IQ2 tensor, not the whole GGUF')
        if metadata['shape'] != [K, N]:
            raise ValueError('Gemma Q shape does not match the audited engine hook')
        raw_path.write_bytes(raw)
        meta_path.write_text(json.dumps(metadata, indent=2) + '\n')
    weights = weights_from_ggml(raw, K, N, Oracle())
    # Packing is a test control, not part of the native IQ2 inference ABI.
    with set_current_device(NPU2()):
        reference = engine_control_gemm().pack_b(weights.T)
        contract = control_contract()
    data = package_bytes(raw, reference, metadata)
    report = inspect_package(data)
    (out / 'package.bin').write_bytes(data)
    (out / 'reference.bfp.bin').write_bytes(reference.tobytes())
    report.update(status='prepared', hardware_dispatch=False, scope='one_Gemma_layer0_Q_prefill_sidecar',
                  reference_purpose='same IQ2 weights decoded to BF16/RNE and SDK BFP/floor',
                  reference_control=contract,
                  package_sha256=hashlib.sha256(data).hexdigest(),
                  reference_BFP_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
                  provenance='provenance.json', limits=['not a full IQ2 model', 'remaining projections/decode use Q4NX',
                  'the engine still keeps original Q4NX and expanded prefill allocations'])
    (out / 'package.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Prepared:', out / 'package.json', flush=True)


if __name__ == '__main__':
    main()
