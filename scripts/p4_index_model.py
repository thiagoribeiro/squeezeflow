#!/usr/bin/env python3
"""Inventory a complete GGUF and prepare compact loader metadata, without expanding weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from iq2.compact_gguf import MappedGGUF,read_index,storage_summary
from iq2.gguf_fixture import HttpRanges
from iq2.prefill_package import URL,COMMIT,GGUF_TENSOR
from iq2.reference import decode_ggml


class BoundedRanges(HttpRanges):
    """Reuse the validated HTTP-range protocol with an eight-page FIFO window."""
    def read(self,count):
        result=super().read(count)
        while len(self.cache)>8: self.cache.pop(next(iter(self.cache)))
        return result


def index_model(args,out):
    if args.gguf:
        with MappedGGUF(args.gguf) as model:
            index=model.index
            candidates=[t for t in index['tensors'] if t['ggml_type']==16]
            chosen=next((t for t in candidates if t['name']==GGUF_TENSOR),candidates[0] if candidates else None)
            if chosen:
                with model.tensor(chosen['name'],require_iq2=True) as view: sample=bytes(view[:264])
        source={'local_file':str(args.gguf.resolve()),'mapping':'read-only compact GGUF; no dequantized model copy'}
    else:
        print('Reading the complete GGUF directory using bounded HTTP ranges:',URL,flush=True)
        reader=BoundedRanges(URL)
        index=read_index(reader)
        candidates=[t for t in index['tensors'] if t['ggml_type']==16]
        chosen=next((t for t in candidates if t['name']==GGUF_TENSOR),candidates[0] if candidates else None)
        if chosen:
            reader.seek(chosen['file_offset']);sample=reader.read(264)
        source={'url':URL,'commit':COMMIT,'downloaded_bytes':reader.downloaded,
                'retained_HTTP_cache_bytes':sum(map(len,reader.cache.values())),
                'local_model_available':False,'limits':'Remote directory inventory; full model file has not been downloaded.'}
    index['source']=source
    (out/'model-index.json').write_text(json.dumps(index,indent=2,allow_nan=False)+'\n')
    report={'status':'compact_model_directory_indexed','storage':storage_summary(index),'source':source,
            'engine_integrated':False,'whole_model_inference':False,
            'RAM_saving_during_inference_demonstrated':False,
            'next_work':'Use this manifest in the FastFlowLM loader allocation/load hooks; implement consumers for every required tensor format.'}
    if chosen:
        if len(sample)!=264:raise ValueError('Truncated IQ2 sample')
        decode_ggml(sample)
        (out/'sample-iq2.bin').write_bytes(sample)
        report['sample']={'tensor':chosen['name'],'file_offset':chosen['file_offset'],
                          'bytes':264,'sha256':hashlib.sha256(sample).hexdigest(),'GGML_reference_host':'pass'}
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['storage'],indent=2),flush=True)
    print('Evidence:',out/'result.json',flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gguf',type=Path,help='Existing full model; otherwise inspect the pinned Gemma IQ2 via ranges')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'artifacts/p4/model-index')
    args=parser.parse_args(argv)
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    try:
        index_model(args,out)
    except Exception as error:
        report={'status':'failed','error':str(error),'engine_integrated':False,
                'whole_model_inference':False,'RAM_saving_during_inference_demonstrated':False}
        (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        print('Evidence:',out/'result.json',flush=True)
        raise


if __name__=='__main__':main()
