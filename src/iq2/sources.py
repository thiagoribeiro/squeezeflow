"""Read the exact GGML source snapshot audited for this experiment."""

from functools import lru_cache
import hashlib
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
COMMIT = 'b9fcf77a499205b15bed35b7b2f3495571bca8cf'
PINS = {'ggml-common.h': '1dbbe326d0fc6a5ce8a86d237cb94901340443af',
        'ggml-quants.c': '40ffe1e6bfda4797708607684c0de332aec3e06e',
        'ggml.h': 'a223d69f591e40d6035af6195da6c52d56082da6'}


@lru_cache
def source(name):
    directory = 'include' if name == 'ggml.h' else 'src'
    data = (ROOT / 'artifacts/upstream-sources/llama.cpp/ggml' / directory / name).read_bytes()
    digest = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
    if digest != PINS[name]:
        raise ValueError('GGML source does not match its pinned Git blob: ' + name)
    return data.decode()


def table_body(dtype, name, count):
    pattern = r'GGML_TABLE_BEGIN\(' + dtype + r',\s*' + name + r',\s*' + str(count) + r'\)(.*?)GGML_TABLE_END\(\)'
    match = re.search(pattern, source('ggml-common.h'), re.S)
    if match is None:
        raise ValueError('Pinned GGML table was not found: ' + name)
    return match.group(1)


@lru_cache
def table(dtype, name, count):
    values = tuple(int(v, 0) for v in re.findall(r'0x[0-9a-fA-F]+|\b\d+\b', table_body(dtype, name, count)))
    if len(values) != count:
        raise ValueError('Incorrect table length: ' + name)
    return values


def ggml_decoder_source():
    text = source('ggml-quants.c')
    start = text.index('void dequantize_row_iq2_xxs(')
    opening = text.index('{', start)
    depth = 0
    for pos in range(opening, len(text)):
        depth += (text[pos] == '{') - (text[pos] == '}')
        if depth == 0:
            return text[start:pos + 1] + '\n'
    raise ValueError('Incomplete upstream decoder')
