"""Fixed, versioned sidecar contract for one Gemma E2B prefill Q projection."""

import hashlib
import struct
import numpy as np

from .fused import LAYOUT, pack_iq2_tiles

M, K, N, LAYER = 256, 1536, 2048, 0
BASE_MODEL = 'google/gemma-4-E2B-it'
GGUF_TENSOR = 'blk.0.attn_q.weight'
HF_TENSOR = 'model.layers.0.self_attn.q_proj.weight'
REPO = 'san27079/Gemma-4-E2B-it-GGUF'
COMMIT = 'b4cb0ba1e9f3a66a853879b7c94e4b41b74ed99a'
FILE = 'Gemma-4-E2B-it-IQ2_XXS.gguf'
URL = f'https://huggingface.co/{REPO}/resolve/{COMMIT}/{FILE}'
METADATA = {'general.architecture': 'gemma4', 'gemma4.embedding_length': K,
            'gemma4.block_count': 35, 'gemma4.attention.head_count': 8}
HEADER = struct.Struct('<8s8I4Q32s32s')
MAGIC = b'FLMIQ2\0\1'


def fnv64(raw):
    value = 14695981039346656037
    for byte in raw:
        value = ((value ^ int(byte)) * 1099511628211) & ((1 << 64) - 1)
    return value


def package_bytes(raw, bfp, provenance):
    if (provenance.get('tensor') != GGUF_TENSOR or provenance.get('shape') != [K, N]
            or provenance.get('ggml_type') != 16 or provenance.get('validated_metadata') != METADATA
            or provenance.get('source') != URL or provenance.get('commit') != COMMIT
            or provenance.get('sha256') != hashlib.sha256(raw).hexdigest()):
        raise ValueError('Sidecar must come from the pinned Gemma tensor and validated engine metadata')
    if len(raw) != N * (K // 256) * 66:
        raise ValueError('Wrong IQ2 tensor size')
    packed = pack_iq2_tiles(raw, K, N).tobytes()
    reference = np.asarray(bfp)
    if reference.dtype != np.uint8 or reference.size != K * N * 9 // 8:
        raise ValueError('Wrong prepacked reference BFP payload')
    reference = reference.tobytes()
    header = HEADER.pack(MAGIC, 1, LAYER, K, N, M, 16, 1, 1, len(packed), len(reference),
                         fnv64(packed), fnv64(reference), hashlib.sha256(raw).digest(), hashlib.sha256(packed).digest())
    return header + packed


def inspect_package(data):
    if len(data) < HEADER.size:
        raise ValueError('Truncated IQ2 package')
    magic, version, layer, k, n, m, kind, layout, target, length, bfp_len, checksum, ref_checksum, raw_sha, packed_sha = HEADER.unpack_from(data)
    if (magic, version, layer, k, n, m, kind, layout, target) != (MAGIC, 1, LAYER, K, N, M, 16, 1, 1):
        raise ValueError('Unsupported IQ2 package target/shape/layout/version')
    payload = data[HEADER.size:]
    if length != N * (K // 256) * 66 or bfp_len != K * N * 9 // 8 or len(payload) != length:
        raise ValueError('IQ2 package byte length mismatch')
    if fnv64(payload) != checksum or hashlib.sha256(payload).digest() != packed_sha:
        raise ValueError('IQ2 package checksum mismatch')
    return {'schema_version': version, 'layer': layer, 'K': k, 'N': n, 'M': m,
            'ggml_type': kind, 'layout': LAYOUT, 'HF_tensor': HF_TENSOR, 'base_model': BASE_MODEL,
            'payload_bytes': length, 'reference_BFP_bytes': bfp_len, 'reference_BFP_fnv64': ref_checksum,
            'raw_GGUF_tensor_sha256': raw_sha.hex(), 'private_payload_sha256': packed_sha.hex()}
