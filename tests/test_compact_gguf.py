"""Whole-directory compact views, bounds, and the C++ mmap runtime contract."""
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from iq2.compact_gguf import read_index,MappedGGUF,storage_summary
from iq2.fixtures import random_blocks
from scripts import p4_index_model


def text(value):
    value=value.encode();return struct.pack('<Q',len(value))+value


def model_bytes(*,truncate=0,duplicate=False,overlap=False):
    raw=random_blocks(8)
    metadata=text('general.architecture')+struct.pack('<I',8)+text('gemma4')
    metadata+=text('tokenizer.test')+struct.pack('<IIQ',9,8,2)+text('one')+text('two')
    head=b'GGUF'+struct.pack('<IQQ',3,3,2)+metadata
    head+=text('blk.0.attn_q.weight')+struct.pack('<IQQIQ',2,256,8,16,0)
    head+=text('blk.0.attn_q.weight' if duplicate else 'norm.weight')+struct.pack('<IQIQ',1,4,0,0 if overlap else 544)
    head+=text('opaque.weight')+struct.pack('<IQIQ',1,256,999,576)
    head+=bytes((-len(head))%32)
    payload=raw+bytes(544-len(raw))+struct.pack('<4f',1,2,3,4)+bytes(16)+bytes(100)
    data=head+payload
    return data[:-truncate] if truncate else data,raw


class CompactLoaderTests(unittest.TestCase):
    def test_actual_local_CLI_writes_manifest_and_explicit_non_inference_result(self):
        data,_=model_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);gguf=root/'model.gguf';gguf.write_bytes(data)
            out=root/'output'
            p4_index_model.main(['--gguf',str(gguf),'--output-dir',str(out)])
            result=json.loads((out/'result.json').read_text())
            self.assertEqual(result['status'],'compact_model_directory_indexed')
            self.assertFalse(result['whole_model_inference'])
            self.assertFalse(result['RAM_saving_during_inference_demonstrated'])
            self.assertEqual((out/'sample-iq2.bin').stat().st_size,264)
            with patch.object(p4_index_model,'BoundedRanges',side_effect=OSError('offline')):
                with self.assertRaises(OSError):p4_index_model.main(['--output-dir',str(out)])
            self.assertEqual(json.loads((out/'result.json').read_text())['status'],'failed')

    def test_full_index_keeps_compact_payloads_and_labels_unknown_formats(self):
        data,raw=model_bytes()
        index=read_index(io.BytesIO(data),len(data))
        self.assertEqual(len(index['tensors']),3)
        iq2,norm,unknown=index['tensors']
        self.assertEqual(iq2['payload_bytes'],len(raw))
        self.assertEqual(norm['payload_bytes'],16)
        self.assertIsNone(unknown['payload_bytes'])
        self.assertFalse(unknown['native_decoder_available'])
        summary=storage_summary(index)
        self.assertEqual(summary['IQ2_matrix_payload_bytes'],528)
        self.assertEqual(summary['same_matrices_nominal_Q4NX_bytes'],1280)
        self.assertFalse(index['RAM_saving_during_inference_demonstrated'])

    def test_views_are_readonly_and_share_mapping_without_expansion(self):
        data,raw=model_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.gguf';path.write_bytes(data)
            with MappedGGUF(path) as model:
                with model.tensor('blk.0.attn_q.weight',require_iq2=True) as view:
                    self.assertTrue(view.readonly)
                    self.assertIs(view.obj,model.mapping)
                    self.assertEqual(view.nbytes,528)
                    self.assertEqual(view.tobytes(),raw)
                    with self.assertRaises(TypeError):view[0]=0
                with self.assertRaises(ValueError):model.tensor('opaque.weight',require_iq2=True)
                with model.tensor('opaque.weight') as view:self.assertEqual(view.nbytes,100)

    def test_truncation_duplicates_overlap_and_invalid_headers_are_rejected(self):
        data,_=model_bytes()
        cases=[b'',b'FUGG'+data[4:],model_bytes(duplicate=True)[0],model_bytes(overlap=True)[0]]
        # Truncate inside the last known F32 tensor by removing its successor.
        short=data[:len(data)-120]
        cases.append(short)
        for value in cases:
            with self.assertRaises((ValueError,EOFError)):read_index(io.BytesIO(value),len(value))

    def test_actual_CPP_loader_matches_python_views_and_keeps_view_owner_alive(self):
        import fastflow_sdk_fastflowlm as flm
        data,raw=model_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);gguf=base/'model.gguf';gguf.write_bytes(data)
            index=read_index(io.BytesIO(data),len(data))
            manifest=base/'index.json';manifest.write_text(json.dumps(index))
            source=base/'check.cpp'
            source.write_text('''#include "p4_compact_weights.hpp"
#include <cassert>
#include <iostream>
int main(int argc,char** argv) {
  try {
    p4compact::Tensor view;
    { p4compact::Weights model(argv[1],argv[2]);
      view=model.tensor("blk.0.attn_q.weight",true);
      assert(view.size==528);
      bool rejected=false;
      try { model.tensor("opaque.weight",true); } catch(const std::runtime_error&) { rejected=true; }
      assert(rejected);
    }
    auto bytes=view.bytes();
    std::cout.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
    return 0;
  } catch(const std::exception&) { return 3; }
}
''')
            exe=base/'check'
            subprocess.run(['c++','-std=c++20','-O2','-I',str(ROOT/'src/compat'),
                            '-I',str(flm.gemma4e_root()/'src/include'),str(source),'-o',str(exe)],check=True,capture_output=True)
            actual=subprocess.run([str(exe),str(gguf),str(manifest)],check=True,capture_output=True)
            self.assertEqual(actual.stdout,raw)
            corrupted=bytearray(data);corrupted[40]^=1;gguf.write_bytes(corrupted)
            self.assertEqual(subprocess.run([str(exe),str(gguf),str(manifest)],capture_output=True).returncode,3)
