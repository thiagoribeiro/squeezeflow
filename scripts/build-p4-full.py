#!/usr/bin/env python3
"""Compile the text-only whole-GGUF engine, without hardware execution."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx',NPU_CACHE_HOME=str(ROOT/'artifacts/npu-cache'),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from aie.utils import set_current_device
from aie.iron.device import NPU2
from iq2.gguf_operator import GGUFDecode
from iq2.full_engine import copy_full_engine
from iq2.gguf_reference import GGUFOracle,HostGGUFDecode,records,BYTES
from iq2.compact_gguf import MappedGGUF
import numpy as np
import fastflow_sdk_fastflowlm as flm
import fastflow_sdk_runtime as runtime
import fastflow_sdk_compiler as compiler


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare_fixtures(out):
    complete=json.loads((ROOT/'artifacts/p4/complete-model/result.json').read_text())
    if complete['status']!='full_GGUF_verified_and_compact_loader_checked':raise ValueError('Verified full GGUF required')
    oracle=GGUFOracle();decoder=HostGGUFDecode();checks=[];cases=[]
    packet=np.zeros((4096,180),np.uint8);packet[:,0]=16;offset=0
    with MappedGGUF(complete['checkpoint']) as model:
        for tensor in model.index['tensors']:
            kind=tensor['ggml_type']
            if kind not in BYTES:continue
            with model.tensor(tensor['name']) as view:raw=bytes(view[:4*BYTES[kind]])
            packed=records(kind,raw);np.testing.assert_array_equal(decoder(packed),oracle(kind,raw))
            packet[offset:offset+4]=packed.reshape(4,180);offset+=4
            checks.append({'tensor':tensor['name'],'format':tensor['format'],'blocks':4,'bits_equal_GGML':True})
        targets=[('blk.0.attn_q.weight',2048),('blk.0.attn_k.weight',256),('blk.0.attn_v.weight',256),
                 ('token_embd.weight',8192),('per_layer_model_proj.weight',8960),
                 ('blk.0.attn_output.weight',1536),('blk.4.attn_output.weight',1536),
                 ('blk.0.ffn_down.weight',1536),('blk.15.ffn_down.weight',1536),
                 ('blk.0.proj.weight',1536),('blk.15.ffn_up.weight',12288)]
        for i,(name,nrows) in enumerate(targets):
            t=model.tensors[name];k=t['shape'][0];rowbytes=t['payload_bytes']//t['shape'][1]
            if t['shape'][1]<nrows:raise ValueError('Matrix fixture exceeds tensor rows: '+name)
            with model.tensor(name) as view:raw=bytes(view[:nrows*rowbytes])
            words=np.frombuffer(raw,'<u2').copy() if t['ggml_type']==30 else oracle(t['ggml_type'],raw)
            column=min(537,k-1)
            file=f'matrix-selftest-{i}.expected';words.reshape(nrows,k)[:,[17,column]].T.copy().tofile(out/file)
            cases.append({'tensor':name,'K':k,'N':nrows,'second_column':column,'expected':file,'kind':t['ggml_type']})
    packet.tofile(out/'decoder-selftest.input');decoder(packet.reshape(-1)).tofile(out/'decoder-selftest.expected')
    (out/'matrix-selftest.json').write_text(json.dumps(cases,indent=2)+'\n')
    (out/'host-reference.json').write_text(json.dumps({'status':'all_quantized_tensor_samples_pass',
        'checked_tensors':len(checks),'checks':checks,'host_source_SHA256':decoder.source_sha256,'native_selftest_blocks':4096},indent=2)+'\n')
    print('Host GGUF tensors:',len(checks),'PASS',flush=True)


def main():
    out=ROOT/'artifacts/p4/full-model';out.mkdir(parents=True,exist_ok=True)
    proof=json.loads((ROOT/'artifacts/p4/engine-embeddings/build.json').read_text())
    protected=dict(proof['protected_artifact_hashes'])
    protected[str(Path(proof['library']).relative_to(ROOT))]=proof['library_SHA256']
    for name,digest in protected.items():
        if sha(ROOT/name)!=digest:raise ValueError('Protected artifact changed: '+name)
    report={'status':'building','hardware_dispatch':False,'whole_model_inference_validated':False,
            'scope':'All text model weights from GGUF; NPU dequant+BF16 GEMM, original attention/KV, decode via prefill',
            'stages':{},'protected_artifact_hashes':protected}
    try:
        prepare_fixtures(out)
        with set_current_device(NPU2()),(out/'operator-build.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            built=GGUFDecode(nblocks=4096).compile()
        assets=out/'assets/Gemma4-E2B-IT-NPU2';assets.mkdir(parents=True,exist_ok=True)
        baseline=ROOT/'artifacts/p0/gemma4-gemm-dequant'
        for file in (baseline/'xclbins/Gemma4-E2B-IT-NPU2').iterdir():
            if file.is_file():shutil.copy2(file,assets/file.name)
        shutil.copy2(built.image,assets/'gguf_decode.xclbin')
        shutil.copy2(built.entry.directory/'insts.bin',assets/'gguf_decode.bin')
        for name in ['decoder-selftest.input','decoder-selftest.expected','matrix-selftest.json']:
            shutil.copy2(out/name,assets/name)
        for file in out.glob('matrix-selftest-*.expected'):shutil.copy2(file,assets/file.name)
        copied=out/'source';copy_full_engine(flm.gemma4e_root()/'src/detail/gemma4e_npu',copied)
        includes=[ROOT/'src/compat',ROOT/'artifacts/upstream-sources/FastFlow-SDK/examples/iron/gemma4_gemm_dequant',
                  copied,Path(compiler.__file__).parent/'include']
        cache=baseline/'engine';bundle=out/'bundle'
        commands=[('configure',['cmake','-S',str(flm.gemma4e_root()),'-B',str(cache),'-G','Ninja',
           '-DCMAKE_BUILD_TYPE=Release','-DFASTFLOW_SDK_ROOT='+str(runtime.package_root()),
           '-DFLM_ENGINE_LIB_DIR='+str(flm.engine_lib_dir()),'-DFLM_IRON_INCLUDE_DIRS='+';'.join(map(str,includes)),
           '-DFLM_EXTENSION_ENGINE_HEADER=p4_full_overrides.hpp',
           '-DFLM_OVERRIDE_FLAGS=-include "'+str(ROOT/'src/compat/p0_sdk_includes.hpp')+'"',
           '-DFLM_EXTENSION_BUNDLE_DIR='+str(bundle),'-DFLM_GEMMA4_XCLBIN_DIR='+str(assets),
           '-DCMAKE_PROJECT_INCLUDE='+str(ROOT/'src/compat/p4_full_source.cmake'),'-DP4_ENGINE_COPY='+str(copied)]),
          ('extension',['cmake','--build',str(cache),'--parallel','2'])]
        env=dict(os.environ,CARGO_HOME=str(ROOT/'artifacts/cargo'),FLM_DISABLE_UPDATE_CHECK='1')
        for name,command in commands:
            print(name,'log:',out/(name+'.log'),flush=True)
            with (out/(name+'.log')).open('w') as log:result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
            report['stages'][name]=result.returncode
            if result.returncode:raise RuntimeError(name+' failed; see '+str(out/(name+'.log')))
        for name,digest in protected.items():
            if sha(ROOT/name)!=digest:raise ValueError('Protected artifact changed: '+name)
        paths=[ROOT/'src/compat/p4_full_overrides.hpp',ROOT/'src/compat/p4_full_source.cmake',ROOT/'src/compat/p4_embedding.hpp',
               ROOT/'src/compat/p4_compact_weights.hpp',ROOT/'src/compat/p4_q5.hpp',ROOT/'src/iq2/full_engine.py',
               ROOT/'src/iq2/gguf_decode.cc',ROOT/'src/iq2/gguf_operator.py',ROOT/'src/iq2/gguf_reference.py',
               ROOT/'src/iq2/kernel_source.py',ROOT/'src/iq2/kernel_grouped.cc',ROOT/'src/iq2/reference.py',ROOT/'src/iq2/sources.py',
               ROOT/'scripts/build-p4-full.py',*copied.iterdir()]
        library=bundle/'lib/libgemma4e_open_extension.so'
        report.update(status='whole_GGUF_extension_built_native_validation_pending',library=str(library),library_SHA256=sha(library),
                      image_SHA256=sha(assets/'gguf_decode.xclbin'),source_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths if p.is_file()},
                      asset_sha256={str(p.relative_to(ROOT)):sha(p) for p in assets.iterdir() if p.is_file()})
    except BaseException as error:report.update(status='failed',error=str(error));raise
    finally:(out/'build.json').write_text(json.dumps(report,indent=2)+'\n');print('Evidence:',out/'build.json',flush=True)


if __name__=='__main__':main()
