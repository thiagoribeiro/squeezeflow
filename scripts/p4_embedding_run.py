#!/usr/bin/env python3
"""Validate GGUF embedding rows in the real NPU engine and measure process RAM."""
import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
from iq2.compact_gguf import MappedGGUF
from iq2.compact_embedding import CompactEmbeddingProbe
from iq2.q5_oracle import Q5Oracle
from iq2.reference import bf16_bits
from p4_prepare_model import file_sha
import p0_baseline as baseline

MODEL='gemma4-open-it:e2b'
BUILD=ROOT/'artifacts/p4/engine-embeddings'
COMPLETE=ROOT/'artifacts/p4/complete-model'
BINDINGS={'token_embd.weight':np.sqrt(np.float32(1536)), 'per_layer_token_embd.weight':np.float32(16)}


@contextlib.contextmanager
def environment(values):
    old={key:os.environ.get(key) for key in values}
    try:
        for key,value in values.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=str(value)
        yield
    finally:
        for key,value in old.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value


def host_check(checkpoint):
    oracle=Q5Oracle();probe=CompactEmbeddingProbe()
    rows=[0,1,2,10,42,1000,10000,128000,255999,256000,256001,262143]
    checks=[]
    with MappedGGUF(checkpoint) as model:
        for name,scale in BINDINGS.items():
            for token in rows:
                with model.row(name,token) as view:raw=bytes(view)
                expected=oracle(raw)
                np.testing.assert_array_equal(probe(raw).view(np.uint32),expected.view(np.uint32))
                np.testing.assert_array_equal(probe(raw,float(scale)),bf16_bits(expected*scale))
                checks.append({'tensor':name,'token':token,'FP32_bits_equal_GGML':True,'scaled_BF16_bits_equal':True,
                               'compressed_bytes':len(raw),'row_SHA256':hashlib.sha256(raw).hexdigest()})
    return {'status':'real_GGUF_embedding_rows_pass','row_checks':checks,'GGML_oracle_source_SHA256':oracle.source_sha256,
            'old_persistent_Q8_embedding_bytes':262144*(1536+8960)*9//8,
            'compact_embedding_output_scratch_bytes':(1536+8960)*2,
            'decoder_tile_scratch_bytes':256*4,
            'limits':'Allocation accounting and host checks; inference RAM saving requires the native engine run.'}


def check_captures(directory,checkpoint):
    oracle=Q5Oracle();checks=[]
    with MappedGGUF(checkpoint) as model:
        for name,scale in BINDINGS.items():
            for phase in ['prefill','decode']:
                prefix=directory/(name+'-'+phase)
                metadata=json.loads(prefix.with_suffix(prefix.suffix+'.json').read_text())
                if metadata.get('tensor')!=name or metadata.get('phase')!=phase or metadata.get('dtype')!='BF16_RNE':
                    raise ValueError('Unexpected embedding capture provenance')
                if np.float32(metadata['scale'])!=scale:raise ValueError('Embedding scale changed')
                with model.row(name,metadata['token']) as view:raw=bytes(view)
                expected=bf16_bits(oracle(raw)*scale)
                actual=np.fromfile(str(prefix)+'.u16',np.uint16)
                np.testing.assert_array_equal(actual,expected)
                checks.append({'tensor':name,'phase':phase,'token':metadata['token'],'elements':actual.size,
                               'BF16_bits_equal_GGML':True,'output_SHA256':hashlib.sha256(actual.tobytes()).hexdigest()})
    return checks


def reusable_baseline(directory):
    directory=Path(directory).resolve()
    result=json.loads((directory/'result.json').read_text())
    expected={'status':'pass','sdk_version':'0.1.0','model':MODEL,'backend':'flm','context':2048,
              'max_tokens':32,'seed':42,'temperature':0,'iterations':10,'prompt':baseline.PROMPT,'logprobs':True}
    if any(result.get(key)!=value for key,value in expected.items()) or len(result.get('samples',[]))!=10:
        raise ValueError('Reusable baseline must be a completed matching ten-request measurement')
    extension=result.get('extension',{})
    library=ROOT/'artifacts/p0/gemma4-gemm-dequant/engine/bundle/lib/libgemma4e_open_extension.so'
    if not extension.get('mapped_by_server') or extension.get('library_sha256')!=file_sha(library):
        raise ValueError('Reusable baseline used a different or unmapped library')
    weights=result.get('model_files',[])
    if not weights:raise ValueError('Reusable baseline has no checkpoint hashes')
    for weight in weights:
        if file_sha(weight['path'])!=weight['sha256']:raise ValueError('Baseline checkpoint changed: '+weight['path'])
    return directory


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host-only',action='store_true',help='Validate actual GGUF rows without starting an NPU server')
    parser.add_argument('--reuse-baseline',type=Path,help='Reuse a completed matching baseline after checking its library and checkpoint hashes')
    args=parser.parse_args(argv)
    BUILD.mkdir(parents=True,exist_ok=True)
    prepared=json.loads((COMPLETE/'result.json').read_text())
    checkpoint=Path(prepared['checkpoint'])
    if prepared.get('status')!='full_GGUF_verified_and_compact_loader_checked':raise ValueError('Complete GGUF verification is required')
    if file_sha(checkpoint)!=prepared['publisher_SHA256']:raise ValueError('GGUF payload changed since publisher verification')
    proof=host_check(checkpoint)
    (BUILD/'host-reference.json').write_text(json.dumps(proof,indent=2)+'\n')
    print('Host GGUF rows:',len(proof['row_checks']),'PASS',flush=True)
    if args.host_only:return
    build=json.loads((BUILD/'build.json').read_text())
    if build.get('status')!='compact_embedding_extension_built':raise ValueError('Build the embedding extension first')
    for name,digest in build['source_sha256'].items():
        if file_sha(ROOT/name)!=digest:raise ValueError('Built embedding source changed: '+name)
    if file_sha(build['library'])!=build['library_SHA256']:raise ValueError('Built library changed')
    for name,digest in build['protected_artifact_hashes'].items():
        if file_sha(ROOT/name)!=digest:raise ValueError('Protected artifact changed: '+name)
    out=BUILD/dt.datetime.now(dt.timezone.utc).strftime('run-%Y%m%dT%H%M%S.%fZ');out.mkdir()
    report={'status':'running','whole_IQ2_model_inference':False,
            'scope':'Q5_K GGUF embeddings inside FastFlowLM; projections and head remain Q4NX on NPU',
            'GGUF_publisher_SHA256':prepared['publisher_SHA256'],'host_reference':str(BUILD/'host-reference.json'),
            'quality_assessment':'pending; a different embedding quantization can change model output',
            'RAM_saving_during_inference_demonstrated':False}
    common=['--model',MODEL,'--iterations','10','--max-tokens','32','--context','2048','--skip-pull','--logprobs']
    try:
        variables={'FLM_P4_GGUF_MODEL':None,'FLM_P4_GGUF_INDEX':None,'FLM_P4_EMBED_CAPTURE':None}
        original=ROOT/'artifacts/p0/gemma4-gemm-dequant/engine/bundle/extension.json'
        baseline_dir=out/'baseline'
        if args.reuse_baseline:
            baseline_dir=reusable_baseline(args.reuse_baseline)
            report['baseline_reused_from']=str(baseline_dir)
            print('Reusing verified baseline:',baseline_dir,flush=True)
        else:
            print('engine baseline Q8 embeddings',flush=True)
            with environment(variables):
                baseline.main(common+['--model-extension',str(original),'--output-dir',str(baseline_dir)])
        print('engine candidate compact GGUF embeddings',flush=True)
        capture=out/'embedding-capture'
        with environment(dict(zip(variables,[checkpoint,COMPLETE/'model-index.json',capture]))):
            baseline.main(common+['--model-extension',str(BUILD/'bundle/extension.json'),
                                  '--output-dir',str(out/'candidate'),'--require-iron'])
        results={'baseline':json.loads((baseline_dir/'result.json').read_text()),
                 'candidate':json.loads((out/'candidate/result.json').read_text())}
        for arm,result in results.items():
            if result.get('status')!='pass' or not result.get('extension',{}).get('mapped_by_server'):
                raise ValueError('Engine did not finish with expected extension: '+arm)
        log=(out/'candidate/server.log').read_text(errors='replace')
        for name in BINDINGS:
            if ('LOAD tensor='+name+' source=GGUF_Q5_K') not in log:
                raise ValueError('Missing compact embedding load marker: '+name)
        report['embedding_capture_checks']=check_captures(capture,checkpoint)
        report['memory']={arm:result['memory'] for arm,result in results.items()}
        old=results['baseline']['memory']['peak_server_tree_pss_kib'];new=results['candidate']['memory']['peak_server_tree_pss_kib']
        report['sampled_peak_PSS_difference_kib']=old-new
        report['sampled_peak_PSS_reduction_fraction']=1-new/old
        # Swap can make PSS alone look smaller: report the combined resident and swapped footprint too.
        totals={arm:result['memory']['peak_server_tree_pss_kib']+result['memory']['peak_server_tree_swap_kib'] for arm,result in results.items()}
        report['peak_PSS_plus_peak_swap_kib']=totals
        report['RAM_saving_during_inference_demonstrated']=new<old and totals['candidate']<totals['baseline']
        report['generation_summary']={arm:result['summary'] for arm,result in results.items()}
        report.update(status='compact_GGUF_embedding_engine_run_pass',hardware_dispatch=True,
                      paired_request_count=10,whole_IQ2_model_inference=False,
                      limits=['Hybrid checkpoint experiment; only embeddings are read from GGUF.',
                              'Peak PSS sampled once per second; not an exact load peak or a complete device allocation census.',
                              'Outputs may differ because embeddings use a different quantization; no whole-model quality acceptance.'])
    except BaseException as error:
        report.update(status='failed',error=str(error));raise
    finally:
        (out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print('Evidence:',out/'result.json',flush=True)


if __name__=='__main__':main()
