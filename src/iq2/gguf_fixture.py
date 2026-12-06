"""Read a small IQ2_XXS sample from GGUF v3 LE, locally or by HTTP ranges.

This is a fixture extractor, not a model loader. See ggml/docs/gguf.md.
Remote files are addressed by an immutable Hugging Face commit; only fetched
ranges are hashed. No claim is made to verify the complete model's digest.
"""

import hashlib
import math
import re
import struct
import urllib.request


class HttpRanges:
    def __init__(self, url, opener=None):
        self.url = url
        self.opener = opener or urllib.request.build_opener()
        self.position = 0
        self.size = None
        self.cache = {}
        self.downloaded = 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset + (self.position if whence == 1 else 0)
        if whence not in (0, 1) or position < 0 or (self.size is not None and position > self.size):
            raise ValueError('Invalid GGUF seek')
        self.position = position

    def read(self, count):
        if not 0 <= count <= 1024 * 1024:
            raise ValueError('Fixture read exceeds 1 MiB')
        result = bytearray()
        while len(result) < count:
            start = self.position // 65536 * 65536
            if start not in self.cache:
                if len(self.cache) >= 256:
                    raise ValueError('Fixture extraction exceeds 16 MiB of ranges')
                end = start + 65535
                # Distinct URLs prevent intermediary caches from reusing an
                # earlier range response for a later byte interval.
                request = urllib.request.Request(self.url + f'?p1_range={start}', headers={
                    'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
                with self.opener.open(request, timeout=60) as response:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                    if response.status != 206 or match is None:
                        raise RuntimeError('Server did not honor HTTP Range; refusing full model download')
                    first, last, size = map(int, match.groups())
                    if first != start or last != min(end, size - 1) or (self.size is not None and size != self.size):
                        raise RuntimeError('Inconsistent HTTP Content-Range')
                    chunk = response.read(65537)
                    if len(chunk) != last - first + 1:
                        raise EOFError('Truncated or oversized HTTP range')
                    self.size = size
                self.cache[start] = chunk
                self.downloaded += len(chunk)
            chunk = self.cache[start]
            part = chunk[self.position - start:self.position - start + count - len(result)]
            if not part:
                break
            result.extend(part)
            self.position += len(part)
        return bytes(result)


def extract(reader, nblocks=4, *, tensor_name=None, whole_tensor=False, required_metadata=None):
    if nblocks < 4 or nblocks % 4:
        raise ValueError('Sample must contain a positive multiple of four blocks')

    def read(n):
        value = reader.read(n)
        if len(value) != n:
            raise EOFError('Truncated GGUF')
        return value

    def integer(fmt):
        return struct.unpack('<' + fmt, read(struct.calcsize('<' + fmt)))[0]

    def string(keep=False):
        length = integer('Q')
        if length > 1024 * 1024:
            raise ValueError('Oversized GGUF string')
        if keep:
            return read(length).decode('utf-8')
        reader.seek(length, 1)

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(kind):
        if kind in sizes:
            reader.seek(sizes[kind], 1)
        elif kind == 8:
            string()
        elif kind == 9:
            element, count = integer('I'), integer('Q')
            if count > 10_000_000:
                raise ValueError('Oversized GGUF array')
            if element in sizes:
                reader.seek(sizes[element] * count, 1)
            elif element == 8:
                for _ in range(count):
                    string()
            else:
                raise ValueError('Unsupported GGUF array element type')
        else:
            raise ValueError('Unknown GGUF metadata type')

    if read(4) != b'GGUF' or integer('I') != 3:
        raise ValueError('Expected GGUF v3 little endian')
    tensors, metadata = integer('Q'), integer('Q')
    if not 0 < tensors <= 100_000 or metadata > 100_000:
        raise ValueError('Invalid GGUF counts')
    alignment = 32
    observed_metadata = {}
    for _ in range(metadata):
        key, kind = string(True), integer('I')
        if key == 'general.alignment':
            if kind != 4:
                raise ValueError('GGUF alignment must be uint32')
            alignment = integer('I')
        elif required_metadata is not None and key in required_metadata:
            if kind == 8:
                observed_metadata[key] = string(True)
            elif kind == 4:
                observed_metadata[key] = integer('I')
            else:
                raise ValueError('Unexpected type of required GGUF metadata: ' + key)
        else:
            skip(kind)
    if required_metadata is not None and observed_metadata != required_metadata:
        raise ValueError('GGUF architecture/config metadata does not match the selected engine: ' + repr(observed_metadata))
    if not 1 <= alignment <= 65536 or alignment & (alignment - 1):
        raise ValueError('Invalid GGUF alignment')
    selected = None
    for _ in range(tensors):
        name, ndim = string(True), integer('I')
        if not 1 <= ndim <= 4:
            raise ValueError('Invalid GGUF tensor rank')
        shape = [integer('Q') for _ in range(ndim)]
        kind, offset = integer('I'), integer('Q')
        # GGML_TYPE_IQ2_XXS == 16, confirmed in the pinned ggml.h.
        if tensor_name is not None and name == tensor_name and kind != 16:
            raise ValueError('Selected tensor is not IQ2_XXS: ' + name + ', GGML type ' + str(kind))
        if (kind == 16 and selected is None and math.prod(shape) >= nblocks * 256
                and (tensor_name is None or name == tensor_name)):
            if any(d == 0 for d in shape) or shape[0] % 256 or offset % alignment:
                raise ValueError('Invalid IQ2_XXS tensor shape/offset')
            selected = {'tensor': name, 'shape': shape, 'ggml_type': kind, 'tensor_offset': offset}
    if selected is None:
        raise ValueError('No IQ2_XXS tensor large enough for the sample')
    if whole_tensor:
        if tensor_name is None or len(selected['shape']) != 2:
            raise ValueError('Whole-tensor extraction requires a named matrix')
        nblocks = math.prod(selected['shape']) // 256
        if nblocks * 66 > 1024 * 1024:
            raise ValueError('Selected tensor exceeds the explicit 1 MiB extraction budget')
    base = (reader.tell() + alignment - 1) // alignment * alignment
    absolute = base + selected['tensor_offset']
    reader.seek(absolute)
    raw = read(nblocks * 66)
    selected.update(absolute_offset=absolute, blocks=nblocks, bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(), gguf_version=3)
    if required_metadata is not None:
        selected['validated_metadata'] = observed_metadata
    return raw, selected
