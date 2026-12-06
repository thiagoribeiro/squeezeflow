#!/usr/bin/env python3
"""P4.4: model root for the GGUF engine without any Q4NX weight file.

Copies config/tokenizer/template from the catalog model and writes the three
.q4nx files as empty safetensors headers (48 bytes, no tensors). The text
engine reads every language weight from the GGUF; vision/audio are not used.

config.json gets flm_version=1.0.13 (the catalog minimum). Without it the FLM
frontend pulls the model on every start, finds the stubs 'corrupted', deletes
them and downloads 5.7 GB from HuggingFace (observed once in this directory).
Use: P4_MODEL_ROOT=artifacts/p4/no-q4nx/models .venv/bin/python scripts/p41_run.py
"""
import hashlib
import json
from pathlib import Path
import shutil
import struct

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'artifacts/models/models/Gemma4-Open-E2B-IT-NPU2'
TARGET = ROOT / 'artifacts/p4/no-q4nx/models/models/Gemma4-Open-E2B-IT-NPU2'


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    for name in ['tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja']:
        shutil.copy2(SOURCE / name, TARGET / name)
    config = json.loads((SOURCE / 'config.json').read_text())
    config['flm_version'] = '1.0.13'
    (TARGET / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    header = b'{"__metadata__":{"format":"p44-empty"}}'
    header += b' ' * (-len(header) % 8)
    for name in ['model.q4nx', 'vision_weight.q4nx', 'audio_weight.q4nx']:
        (TARGET / name).write_bytes(struct.pack('<Q', len(header)) + header)
    manifest = {p.name: {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                for p in sorted(TARGET.iterdir())}
    (TARGET.parents[2] / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Model root:', TARGET.parents[1])
    print('Total bytes:', sum(v['bytes'] for v in manifest.values()))


if __name__ == '__main__':
    main()
