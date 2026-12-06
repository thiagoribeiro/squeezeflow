#!/usr/bin/env python3
"""First short generation with every language-model weight read from the GGUF."""
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
from p4_prepare_model import file_sha
from p4_embedding_run import environment
import p0_baseline as baseline

BUILD=ROOT/'artifacts/p4/full-model'


def check_log(log,expected_logits):
    required=['DECODER_SELFTEST_PASS formats=IQ2_XXS,Q2_K,Q4_K,Q5_K blocks=4096 state=4',
              'MATRIX_SELFTEST_PASS formats=IQ2_XXS,Q2_K,Q4_K,Q5_K,BF16 state=4',
              'WEIGHTS_LOADED source=GGUF layers=35 persistent_Q4NX_projection_bytes=0']
    for marker in required:
        if marker not in log:raise ValueError('Missing full-model evidence: '+marker)
    basis_cases=re.findall(r'MATRIX_BASIS_CASE_PASS tensor=(\S+) state=4',log)
    if len(basis_cases)!=11 or len(set(basis_cases))!=11:raise ValueError('Incomplete NPU matrix shape self-tests')
    layers=[int(v) for v in re.findall(r'LAYER_BEGIN layer=(\d+) context=\d+',log)]
    logits=re.findall(r'TOKEN_LOGITS_DONE projections=(\d+) dequant_batches=(\d+) state=4',log)
    if len(logits)!=expected_logits or len(layers)!=35*len(logits):raise ValueError('Incomplete whole-model layer/logit traversal')
    if any(layers[i:i+35]!=list(range(35)) for i in range(0,len(layers),35)):
        raise ValueError('Whole-model layer order differs from 0..34')
    if not re.search(r'DECODE_WITH_PREFILL context=\d+',log):raise ValueError('No single-token generation after prefill')
    return {'decoder_selftest_pass':True,'BF16_matrix_basis_selftests_pass':len(basis_cases),
            'completed_full_layer_traversals':len(logits),'layers_per_traversal':35,
            'dequant_batches':int(logits[-1][1]),'NPU_projection_calls':int(logits[-1][0]),
            'decode_path':'prefill_attention_and_GGUF_projections'}


def progress(path,stop):
    seen=0
    while not stop.wait(1):
        if not path.exists():continue
        lines=path.read_text(errors='replace').splitlines()
        for line in lines[seen:]:
            if '[P4FULL]' in line and ('SELFTEST_PASS' in line or 'MATRIX_SELFTEST_BEGIN' in line or 'MATRIX_BASIS_CASE_PASS' in line or 'TOKEN_LOGITS_DONE' in line or
               re.search(r'LAYER_BEGIN layer=(0|10|20|30|34) ',line)):
                print(line,flush=True)
        seen=len(lines)


def main(argv=None,prompt=None,max_tokens=32):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens',type=int,default=4,help='Short functional check first; speed/quality benchmark comes later')
    args=parser.parse_args(argv)
    if not 2<=args.tokens<=max_tokens:parser.error('Use 2..%d tokens'%max_tokens)
    build=json.loads((BUILD/'build.json').read_text())
    if build['status']!='whole_GGUF_extension_built_native_validation_pending':raise ValueError('Build the full GGUF extension first')
    for group in ['source_sha256','asset_sha256','protected_artifact_hashes']:
        for name,digest in build[group].items():
            if file_sha(ROOT/name)!=digest:raise ValueError('Built source/asset changed: '+name)
    if file_sha(build['library'])!=build['library_SHA256']:raise ValueError('Full-model library changed')
    complete=ROOT/'artifacts/p4/complete-model';source=json.loads((complete/'result.json').read_text())
    checkpoint=Path(source['checkpoint'])
    if file_sha(checkpoint)!=source['publisher_SHA256']:raise ValueError('GGUF differs from publisher hash')
    out=BUILD/dt.datetime.now(dt.timezone.utc).strftime('run-%Y%m%dT%H%M%S.%fZ');out.mkdir()
    report={'status':'running','whole_GGUF_text_model_inference':False,'hardware_dispatch':False,
            'all_language_weights_source':'GGUF','GGUF_publisher_SHA256':source['publisher_SHA256'],
            'quality_assessment':'pending','performance_optimized':False,
            'scope':'Text-only Gemma E2B; original attention/KV; NPU dequant and BF16 matrix products; single-token decode via prefill',
            'limits':['This first smoke test is not a ten-request RAM benchmark or a quality study.',
                      'The existing frontend/catalog still opens the Q4NX header/config; language weight values are loaded from GGUF.',
                      'One projection is temporarily expanded in bounded scratch; the complete model is not expanded.',
                      'The initial path repeats dequantization and padded matrix products; performance will be optimized later.']}
    stop=threading.Event();watcher=threading.Thread(target=progress,args=(out/'engine/server.log',stop),daemon=True)
    previous_prompt=baseline.PROMPT
    try:
        baseline.PROMPT=prompt or 'Write a Python function square(x) that returns x*x. Output only code.\n'
        print('Whole GGUF text model:two short requests, NPU self-tests and35 layers per token.',flush=True)
        watcher.start()
        with environment({'FLM_P4_GGUF_MODEL':checkpoint,'FLM_P4_GGUF_INDEX':complete/'model-index.json',
                          'FLM_P4_EMBED_CAPTURE':None,'FLM_P4_FULL_DIAGNOSTIC':out/'diagnostic'}):
            baseline.main(['--model','gemma4-open-it:e2b','--model-extension',str(BUILD/'bundle/extension.json'),
               '--iterations','1','--max-tokens',str(args.tokens),'--context','2048','--skip-pull','--logprobs',
               '--output-dir',str(out/'engine')],diagnostic_only=True)
        engine=json.loads((out/'engine/result.json').read_text())
        if engine['status']!='pass' or not engine['extension'].get('mapped_by_server'):
            raise ValueError('Full GGUF generation did not complete in the selected extension')
        if engine['extension']['library_sha256']!=build['library_SHA256']:raise ValueError('Unexpected model library')
        samples=[engine['warmup'],*engine['samples']]
        tokens=sum(s['usage']['completion_tokens'] for s in samples)
        report['execution']=check_log((out/'engine/server.log').read_text(errors='replace'),tokens)
        outputs=[]
        for sample in samples:
            content=[]
            for event in sample['events']:
                for choice in event.get('choices',[]):
                    content.append(choice.get('delta',{}).get('content') or '')
                    for item in (choice.get('logprobs') or {}).get('content') or []:
                        if not math.isfinite(float(item['logprob'])):raise ValueError('Nonfinite model logprob')
            outputs.append(''.join(content))
        report.update(status='whole_GGUF_text_model_smoke_pass',whole_GGUF_text_model_inference=True,hardware_dispatch=True,
                      generated_tokens=tokens,outputs=outputs,memory=engine['memory'],summary=engine['summary'])
    except BaseException as error:report.update(status='failed',error=str(error));raise
    finally:
        baseline.PROMPT=previous_prompt;stop.set()
        if watcher.is_alive():watcher.join(timeout=2)
        (out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print('Evidence:',out/'result.json',flush=True)


if __name__=='__main__':main()
