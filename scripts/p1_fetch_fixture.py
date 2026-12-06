#!/usr/bin/env python3
"""Acquire a real IQ2 block sample; never download the whole GGUF remotely."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from iq2.gguf_fixture import HttpRanges, extract
from iq2.reference import decode_ggml

REPO = 'NANI-Nithin/Qwen3-0.6B-GGUF'
COMMIT = '92eb3efb58dec03a7e67bdc8720a1539b2594eb9'
FILE = 'Qwen3-0.6B-IQ2_XXS.gguf'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gguf', type=Path, help='Extract from an existing local GGUF instead')
    parser.add_argument('--blocks', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'artifacts/p1/real-fixture')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.gguf:
        with args.gguf.open('rb') as reader:
            raw, report = extract(reader, args.blocks)
        report['source'] = str(args.gguf.resolve())
    else:
        url = f'https://huggingface.co/{REPO}/resolve/{COMMIT}/{FILE}'
        print('Reading GGUF metadata and one tile using HTTP ranges:', url, flush=True)
        reader = HttpRanges(url)
        raw, report = extract(reader, args.blocks)
        report.update(source=url, repository=REPO, commit=COMMIT, remote_size=reader.size,
                      downloaded_bytes=reader.downloaded)
    decode_ggml(raw)  # reject nonfinite scales before dispatch
    report.update(origin='real_gguf', whole_file_hash_verified=False,
                  hash_scope='Only the extracted IQ2 payload; not the complete GGUF')
    (out / 'iq2-xxs.bin').write_bytes(raw)
    (out / 'provenance.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Extracted:', out / 'provenance.json', flush=True)


if __name__ == '__main__':
    main()
