"""P4 compact storage index and zero-copy host views; no whole-model inference yet."""
import hashlib
import math
import mmap
import os
from pathlib import Path
import struct
import zlib

# Exact layouts already used by this project. Other GGML types remain opaque
# compressed spans until their decoder/consumer contracts are implemented.
LAYOUTS = {0: ('F32',1,4), 1: ('F16',1,2), 10: ('Q2_K',256,84),
           12: ('Q4_K',256,144), 13: ('Q5_K',256,176),
           16: ('IQ2_XXS',256,66), 30: ('BF16',1,2)}
META_FORMATS = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
MAX_METADATA_BYTES = 64 * 1024 * 1024


def classify_index(index):
    """Upgrade an existing directory inventory without refetching model bytes."""
    result={**index,'tensors':[]}
    for original in index['tensors']:
        tensor=dict(original)
        if tensor['elements']!=math.prod(tensor['shape']): raise ValueError('Tensor element count differs from shape')
        if tensor['ggml_type'] in LAYOUTS:
            name,block,block_bytes=LAYOUTS[tensor['ggml_type']]
            size=tensor['elements']//block*block_bytes
            if tensor['shape'][0]%block or size>tensor['storage_span_bytes']:
                raise ValueError('Invalid quantized row/payload size')
            tensor.update(format=name,payload_bytes=size,block_elements=block,block_bytes=block_bytes,
                          native_decoder_available=tensor['ggml_type']==16)
        result['tensors'].append(tensor)
    return result


def read_index(reader, file_bytes=None):
    """Index every tensor without materializing or dequantizing its payload."""
    def exact(count):
        data=reader.read(count)
        if len(data)!=count: raise EOFError('Truncated GGUF metadata')
        return data

    def number(fmt): return struct.unpack('<'+fmt,exact(struct.calcsize('<'+fmt)))[0]

    def text(keep=True):
        length=number('Q')
        if length>1024*1024: raise ValueError('Oversized GGUF string')
        if keep: return exact(length).decode('utf-8')
        reader.seek(length,1)

    def skip(kind):
        if kind in META_FORMATS: reader.seek(struct.calcsize('<'+META_FORMATS[kind]),1)
        elif kind==8: text(False)
        elif kind==9:
            element,count=number('I'),number('Q')
            if count>10_000_000: raise ValueError('Oversized GGUF array')
            if element in META_FORMATS: reader.seek(count*struct.calcsize('<'+META_FORMATS[element]),1)
            elif element==8:
                for _ in range(count): text(False)
            else: raise ValueError('Unsupported GGUF metadata array type')
        else: raise ValueError('Unknown GGUF metadata type')

    if exact(4)!=b'GGUF' or number('I')!=3: raise ValueError('Expected GGUF v3 little endian')
    count,metadata_count=number('Q'),number('Q')
    if not 0<count<=100_000 or metadata_count>100_000: raise ValueError('Invalid GGUF counts')
    metadata={}
    seen=set()
    for _ in range(metadata_count):
        key,kind=text(),number('I')
        if key in seen: raise ValueError('Duplicate GGUF metadata key')
        seen.add(key)
        if kind==8: metadata[key]=text()
        elif kind in META_FORMATS: metadata[key]=number(META_FORMATS[kind])
        else: skip(kind)
        if reader.tell()>MAX_METADATA_BYTES: raise ValueError('GGUF metadata exceeds64 MiB budget')
    alignment=metadata.get('general.alignment',32)
    if type(alignment) is not int or not 1<=alignment<=65536 or alignment&(alignment-1):
        raise ValueError('Invalid GGUF alignment')
    tensors=[]
    names=set()
    for _ in range(count):
        name,rank=text(),number('I')
        if name in names or not name or not 1<=rank<=4: raise ValueError('Duplicate tensor or invalid rank/name')
        names.add(name)
        shape=[number('Q') for _ in range(rank)]
        kind,offset=number('I'),number('Q')
        if not all(shape) or offset%alignment: raise ValueError('Invalid tensor dimensions/alignment')
        tensors.append({'name':name,'shape':shape,'ggml_type':kind,'relative_offset':offset,'elements':math.prod(shape)})
        if reader.tell()>MAX_METADATA_BYTES: raise ValueError('GGUF tensor directory exceeds64 MiB budget')
    data_offset=(reader.tell()+alignment-1)//alignment*alignment
    if file_bytes is None:
        file_bytes=getattr(reader,'size',None)
        if file_bytes is None: file_bytes=os.fstat(reader.fileno()).st_size
    if data_offset>=file_bytes: raise ValueError('GGUF payload is absent/truncated')
    tensors.sort(key=lambda t:t['relative_offset'])
    for i,tensor in enumerate(tensors):
        end=tensors[i+1]['relative_offset'] if i+1<len(tensors) else file_bytes-data_offset
        span=end-tensor['relative_offset']
        if span<=0 or tensor['relative_offset']>=file_bytes-data_offset: raise ValueError('Overlapping/out-of-bounds tensors')
        tensor.update(file_offset=data_offset+tensor['relative_offset'],storage_span_bytes=span,
                      format='opaque_ggml_'+str(tensor['ggml_type']),payload_bytes=None,native_decoder_available=False)
        if tensor['ggml_type'] in LAYOUTS:
            name,block,block_bytes=LAYOUTS[tensor['ggml_type']]
            if tensor['shape'][0]%block: raise ValueError('Quantized row has incomplete blocks')
            length=tensor['elements']//block*block_bytes
            if length>span: raise ValueError('Truncated/overlapping tensor payload')
            tensor.update(format=name,payload_bytes=length,native_decoder_available=tensor['ggml_type']==16)
            tensor.update(block_elements=block,block_bytes=block_bytes)
    reader.seek(0)
    digest=hashlib.sha256();crc=0;remaining=data_offset
    while remaining:
        chunk=exact(min(remaining,512*1024));remaining-=len(chunk)
        digest.update(chunk);crc=zlib.crc32(chunk,crc)
    return {'schema_version':1,'gguf_version':3,'source_size_bytes':file_bytes,'data_offset':data_offset,
            'metadata_sha256':digest.hexdigest(),'metadata_crc32':crc,'metadata':metadata,'tensors':tensors,
            'hash_scope':'Metadata and tensor directory only; whole model payload is not hash-verified.',
            'whole_model_inference':False,'RAM_saving_during_inference_demonstrated':False}


def storage_summary(index):
    tensors=index['tensors']
    matrices=[t for t in tensors if t['ggml_type']==16 and len(t['shape'])==2]
    compressed=sum(t['payload_bytes'] for t in matrices)
    nominal=sum(t['elements']*5//8 for t in matrices)
    formats={}
    for tensor in tensors:
        group=formats.setdefault(str(tensor['ggml_type']),{'format':tensor['format'],'tensor_count':0,
            'storage_span_bytes':0,'native_decoder_available':tensor['native_decoder_available']})
        group['tensor_count']+=1
        group['storage_span_bytes']+=tensor['storage_span_bytes']
    return {'tensor_count':len(tensors),'IQ2_XXS_tensor_count':sum(t['ggml_type']==16 for t in tensors),
            'IQ2_matrix_payload_bytes':compressed,'same_matrices_nominal_Q4NX_bytes':nominal,
            'potential_weight_payload_reduction_fraction':1-compressed/nominal if nominal else None,
            'opaque_tensor_count':sum(t['payload_bytes'] is None for t in tensors),
            'formats':formats,
            'full_compressed_file_bytes':index['source_size_bytes'],
            'limits':'Weight byte accounting only; excludes engine allocations/KV/scratch and does not measure inference RAM.'}


class MappedGGUF:
    """Own one read-only mapping. Release tensor memoryviews before closing it."""
    def __init__(self,path):
        self.path=Path(path)
        self.file=self.path.open('rb')
        try:
            self.index=read_index(self.file)
            self.mapping=mmap.mmap(self.file.fileno(),0,access=mmap.ACCESS_READ)
        except BaseException:
            self.file.close()
            raise
        self.tensors={t['name']:t for t in self.index['tensors']}

    def tensor(self,name,*,require_iq2=False):
        tensor=self.tensors[name]
        if require_iq2 and tensor['ggml_type']!=16: raise ValueError('Tensor is not a supported IQ2_XXS payload')
        start=tensor['file_offset']
        size=tensor['payload_bytes'] if tensor['payload_bytes'] is not None else tensor['storage_span_bytes']
        return memoryview(self.mapping)[start:start+size]

    def row(self,name,index):
        tensor=self.tensors[name]
        if (len(tensor['shape'])!=2 or tensor['payload_bytes'] is None
                or type(index) is not int or not 0<=index<tensor['shape'][1]):
            raise ValueError('Invalid compact matrix row')
        row_bytes=tensor['payload_bytes']//tensor['shape'][1]
        start=tensor['file_offset']+index*row_bytes
        return memoryview(self.mapping)[start:start+row_bytes]

    def close(self):
        self.mapping.close()
        self.file.close()

    def __enter__(self): return self
    def __exit__(self,*args): self.close()
