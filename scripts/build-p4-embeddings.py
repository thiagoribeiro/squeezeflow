#!/usr/bin/env python3
"""Build GGUF row embeddings into an owned FastFlowLM NPU engine extension."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from iq2.engine_trace import ORIGINAL_SHA256
import fastflow_sdk_fastflowlm as flm
import fastflow_sdk_runtime as runtime
import fastflow_sdk_compiler as compiler


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_dispatch_header(directory):
    spec=importlib.util.spec_from_file_location('p4_p0_build',ROOT/'scripts/build-p0-override.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.traced_override(
        ROOT/'artifacts/upstream-sources/FastFlow-SDK/examples/iron/gemma4_gemm_dequant/overrides.hpp',directory)


def validate_dispatch_markers(library):
    data=Path(library).read_bytes()
    for marker in [b'IRON_DEQUANT_RETURN state=',b'IRON_Q_PROJ_RETURN state=']:
        if marker not in data:raise ValueError('Compiled library lacks required dispatch marker: '+marker.decode())


def copy_engine(original,copied):
    if sha(original/'gemma4e_npu.cpp')!=ORIGINAL_SHA256:raise ValueError('Installed engine changed')
    shutil.copytree(original,copied,dirs_exist_ok=True)
    header=copied/'gemma4e_npu_detail.hpp'
    text=header.read_text()
    for old,new,count in [('#include "embedding_q8_0.hpp"','#include "p4_embedding.hpp"',1),
                          ('std::unique_ptr<embedding_q8_0>','std::unique_ptr<p4compact::Embedding>',2)]:
        if text.count(old)!=count:raise ValueError('Embedding declaration anchors changed')
        text=text.replace(old,new)
    header.write_text(text)
    source=copied/'gemma4e_npu.cpp';text=source.read_text()
    if text.count('std::make_unique<embedding_q8_0>')!=2:raise ValueError('Embedding allocation anchors changed')
    source.write_text(text.replace('std::make_unique<embedding_q8_0>','std::make_unique<p4compact::Embedding>'))


def main():
    out=ROOT/'artifacts/p4/engine-embeddings';out.mkdir(parents=True,exist_ok=True)
    prepared=json.loads((ROOT/'artifacts/p4/complete-model/result.json').read_text())
    if prepared['status']!='full_GGUF_verified_and_compact_loader_checked':raise ValueError('Prepare full GGUF first')
    protected=json.loads((ROOT/'artifacts/p3/engine-rms-shadow/build.json').read_text())['protected_after']
    protected.update({str(Path(p).relative_to(ROOT)):sha(p) for p in [
        ROOT/'artifacts/p3/engine-rms-shadow/bundle/lib/libgemma4e_open_extension.so',
        ROOT/'artifacts/p3/engine-rms-shadow/bundle/xclbins/Gemma4-E2B-IT-NPU2/layer.xclbin']})
    for name,digest in protected.items():
        if sha(ROOT/name)!=digest:raise ValueError('Protected artifact changed: '+name)
    report={'status':'building','whole_IQ2_model_inference':False,'hardware_dispatch':False,
            'scope':'GGUF Q5_K embeddings; existing Q4NX NPU projections and head',
            'checkpoint_SHA256':prepared['publisher_SHA256'],'stages':{}}
    env=dict(os.environ,CARGO_HOME=str(ROOT/'artifacts/cargo'),FLM_DISABLE_UPDATE_CHECK='1')
    try:
        copied=out/'source';copy_engine(flm.gemma4e_root()/'src/detail/gemma4e_npu',copied)
        cache=ROOT/'artifacts/p0/gemma4-gemm-dequant/engine'
        baseline=ROOT/'artifacts/p0/gemma4-gemm-dequant'
        dispatch_header=prepare_dispatch_header(out/'dispatch-includes')
        includes=[ROOT/'src/compat',dispatch_header.parent,
                  ROOT/'artifacts/upstream-sources/FastFlow-SDK/examples/iron/gemma4_gemm_dequant',
                  Path(compiler.__file__).parent/'include']
        commands=[('configure',['cmake','-S',str(flm.gemma4e_root()),'-B',str(cache),'-G','Ninja',
             '-DCMAKE_BUILD_TYPE=Release','-DFASTFLOW_SDK_ROOT='+str(runtime.package_root()),
             '-DFLM_ENGINE_LIB_DIR='+str(flm.engine_lib_dir()),'-DFLM_IRON_INCLUDE_DIRS='+';'.join(map(str,includes)),
             '-DFLM_EXTENSION_ENGINE_HEADER=p4_embedding_overrides.hpp',
             '-DFLM_OVERRIDE_FLAGS=-include "'+str(ROOT/'src/compat/p0_sdk_includes.hpp')+'"',
             '-DFLM_EXTENSION_BUNDLE_DIR='+str(out/'bundle'),
             '-DFLM_GEMMA4_XCLBIN_DIR='+str(baseline/'xclbins/Gemma4-E2B-IT-NPU2'),
             '-DCMAKE_PROJECT_INCLUDE='+str(ROOT/'src/compat/p4_embedding_source.cmake'),
             '-DP4_ENGINE_COPY='+str(copied)]),('extension',['cmake','--build',str(cache),'--parallel','2'])]
        for name,command in commands:
            print(name+' log:',out/(name+'.log'),flush=True)
            with (out/(name+'.log')).open('w') as log:
                result=subprocess.run(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
            report['stages'][name]=result.returncode
            if result.returncode:raise RuntimeError(name+' failed; see '+str(out/(name+'.log')))
        for name,digest in protected.items():
            if sha(ROOT/name)!=digest:raise ValueError('Protected artifact changed: '+name)
        paths=[ROOT/'src/compat'/name for name in ['p4_embedding.hpp','p4_q5.hpp','p4_compact_weights.hpp',
                'p4_embedding_overrides.hpp','p4_embedding_source.cmake']]
        paths+=[ROOT/'scripts/build-p4-embeddings.py',ROOT/'scripts/build-p0-override.py',dispatch_header,*copied.iterdir()]
        library=out/'bundle/lib/libgemma4e_open_extension.so'
        validate_dispatch_markers(library)
        report.update(status='compact_embedding_extension_built',library=str(library),library_SHA256=sha(library),
                      source_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths if p.is_file()},
                      protected_artifact_hashes=protected)
    except BaseException as error:
        report.update(status='failed',error=str(error));raise
    finally:
        (out/'build.json').write_text(json.dumps(report,indent=2)+'\n');print('Evidence:',out/'build.json',flush=True)


if __name__=='__main__':main()
