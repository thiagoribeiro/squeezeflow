"""Mixed-format checkpoint mapping and resumable, hash-verified acquisition."""
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from iq2.compact_gguf import LAYOUTS,MappedGGUF,read_index,classify_index
from iq2.sources import source
from scripts import p4_prepare_model as prepare


def mixed_model():
    def text(s):
        data=s.encode();return struct.pack('<Q',len(data))+data
    specs=[('blk.0.attn_q.weight',256,8,16),('token_embd.weight',1536,2,13),
           ('per_layer_token_embd.weight',8960,2,13),('bf16.weight',256,2,30),
           ('q2.weight',256,2,10),('q4.weight',256,2,12)]
    header=b'GGUF'+struct.pack('<IQQ',3,len(specs),0)
    payload=bytearray();expected={}
    for name,width,rows,kind in specs:
        payload.extend(bytes((-len(payload))%32))
        header+=text(name)+struct.pack('<IQQIQ',2,width,rows,kind,len(payload))
        _,block,size=LAYOUTS[kind]
        raw=bytes((i%251 for i in range(width*rows//block*size)))
        expected[name]=raw;payload.extend(raw)
    return header+bytes((-len(header))%32)+payload,expected


class Response(io.BytesIO):
    def __init__(self,data,status=206,headers=None):
        super().__init__(data);self.status=status;self.headers=headers or {}


class Opener:
    def __init__(self,data,offset=0,*,status=206,content_range=None):
        self.data=data;self.offset=offset;self.status=status;self.request=None
        self.content_range=content_range
    def open(self,request,timeout):
        self.request=request
        span=self.content_range or f'bytes {self.offset}-{len(self.data)-1}/{len(self.data)}'
        return Response(self.data[self.offset:],self.status,
                        {'Content-Range':span,'Content-Length':str(len(self.data))})


class MixedMappingTests(unittest.TestCase):
    def test_layout_ids_and_block_bytes_match_pinned_GGML(self):
        header=source('ggml.h');blocks=source('ggml-common.h')
        for kind,name in [(10,'Q2_K'),(12,'Q4_K'),(13,'Q5_K'),(16,'IQ2_XXS'),(30,'BF16')]:
            self.assertRegex(header,rf'GGML_TYPE_{name}\s*=\s*{kind}\b')
        self.assertRegex(blocks,r'#define QK_K 256\b')
        import fastflow_sdk_fastflowlm as flm
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cpp=root/'layout.cpp';exe=root/'layout'
            cpp.write_text('#define GGML_COMMON_DECL_C\n#include "ggml-common.h"\n'
                           'static_assert(sizeof(block_q2_K)==84);\n'
                           'static_assert(sizeof(block_q4_K)==144);\n'
                           'static_assert(sizeof(block_q5_K)==176);\n'
                           'static_assert(sizeof(block_iq2_xxs)==66);\nint main(){}\n')
            subprocess.run(['c++','-std=c++20','-I',str(ROOT/'artifacts/upstream-sources/llama.cpp/ggml/src'),
                            str(cpp),'-o',str(exe)],check=True,capture_output=True)

    def test_python_rows_share_readonly_mapping_and_upgrade_old_inventory(self):
        data,expected=mixed_model()
        index=read_index(io.BytesIO(data),len(data))
        old=json.loads(json.dumps(index))
        for tensor in old['tensors']:
            if tensor['ggml_type']!=16:tensor.update(payload_bytes=None,format='opaque')
        upgraded=classify_index(old)
        self.assertEqual(upgraded['tensors'],index['tensors'])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.gguf';path.write_bytes(data)
            with MappedGGUF(path) as model:
                for name,row_bytes in [('token_embd.weight',1056),('per_layer_token_embd.weight',6160)]:
                    with model.row(name,1) as row:
                        self.assertTrue(row.readonly);self.assertIs(row.obj,model.mapping)
                        self.assertEqual(row.tobytes(),expected[name][row_bytes:])
                    for invalid in [-1,2,True,0.5]:
                        with self.assertRaises(ValueError):model.row(name,invalid)

    def test_actual_CPP_inspector_checks_compressed_rows_and_bounds(self):
        import fastflow_sdk_fastflowlm as flm
        data,expected=mixed_model()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'model.gguf';path.write_bytes(data)
            index=read_index(io.BytesIO(data),len(data))
            manifest=root/'index.json';manifest.write_text(json.dumps(index))
            exe=root/'inspect'
            subprocess.run(['c++','-std=c++20','-O2','-I',str(ROOT/'src/compat'),
                            '-I',str(flm.gemma4e_root()/'src/include'),str(ROOT/'src/compat/p4_inspect_model.cpp'),
                            '-o',str(exe)],check=True,capture_output=True)
            result=subprocess.run([str(exe),str(path),str(manifest)],check=True,capture_output=True,text=True)
            report=json.loads(result.stdout)
            self.assertTrue(report['shared_readonly_mapping'])
            self.assertFalse(report['whole_model_inference'])
            self.assertEqual(report['per_layer_embedding_row_bytes'],6160)
            self.assertEqual(report['token_row_crc32'],zlib.crc32(expected['token_embd.weight'][:1056]))
            self.assertEqual(report['last_per_layer_row_crc32'],zlib.crc32(expected['per_layer_token_embd.weight'][6160:]))
            index['tensors'][1]['shape'][1]+=1
            manifest.write_text(json.dumps(index))
            self.assertNotEqual(subprocess.run([str(exe),str(path),str(manifest)],capture_output=True).returncode,0)


class AcquisitionTests(unittest.TestCase):
    data=b'compressed model bytes'*37
    def test_publisher_pointer_is_bounded_and_requires_sha256_and_size(self):
        digest=hashlib.sha256(self.data).hexdigest()
        pointer=f'version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {len(self.data)}\n'.encode()
        self.assertEqual(prepare.parse_pointer(pointer),(digest,len(self.data)))
        for invalid in [b'not a pointer',pointer.replace(b'sha256:',b'sha1:'),pointer+b'x'*8192]:
            with self.assertRaises(ValueError):prepare.parse_pointer(invalid)

    def test_download_resume_and_reuse_verify_whole_file_before_publishing(self):
        for offset in [0,73,len(self.data)]:
            with self.subTest(offset=offset),tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'model.gguf';part=path.with_name(path.name+'.part')
                if offset:part.write_bytes(self.data[:offset])
                opener=Opener(self.data,offset)
                digest=hashlib.sha256(self.data).hexdigest()
                prepare.acquire('https://example.test/model',path,digest,len(self.data),opener=opener)
                self.assertEqual(path.read_bytes(),self.data);self.assertFalse(part.exists())
                if offset<len(self.data):self.assertEqual(opener.request.get_header('Range'),f'bytes={offset}-')
                self.assertEqual(prepare.acquire('unused',path,digest,len(self.data)), 'verified_existing_file')

    def test_bad_hash_truncation_and_ignored_range_never_publish_a_checkpoint(self):
        for case in ['hash','truncated','ignored','wrong_range']:
            with self.subTest(case=case),tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'model.gguf';part=path.with_name(path.name+'.part')
                digest=hashlib.sha256(self.data).hexdigest();offset=0
                if case=='ignored':offset=7;part.write_bytes(self.data[:offset])
                opener=Opener(self.data,offset,status=200 if case=='ignored' else 206)
                if case=='hash':digest='0'*64
                if case=='truncated':
                    opener=Opener(self.data[:-1],content_range=f'bytes 0-{len(self.data)-1}/{len(self.data)}')
                if case=='wrong_range':opener.content_range=f'bytes 1-{len(self.data)-1}/{len(self.data)}'
                with self.assertRaises((ValueError,EOFError)):
                    prepare.acquire('https://example.test/model',path,digest,len(self.data),opener=opener)
                self.assertFalse(path.exists())
                if case in ['hash','truncated']:self.assertTrue(part.exists())

    def test_existing_user_checkpoint_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.gguf';path.write_bytes(b'existing')
            with self.assertRaises(ValueError):
                prepare.acquire('unused',path,hashlib.sha256(self.data).hexdigest(),len(self.data))
            self.assertEqual(path.read_bytes(),b'existing')
