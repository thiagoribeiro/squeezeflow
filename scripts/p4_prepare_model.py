#!/usr/bin/env python3
"""Acquire and verify the pinned full GGUF; prepare compact loader inputs only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from iq2.compact_gguf import MappedGGUF,classify_index,storage_summary
from iq2.prefill_package import URL,COMMIT,FILE

CHUNK=512*1024


def file_sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while data:=stream.read(CHUNK):digest.update(data)
    return digest.hexdigest()


def parse_pointer(raw):
    if len(raw)>8192:raise ValueError('Publisher pointer exceeds budget')
    text=raw.decode('ascii')
    if not text.startswith('version https://git-lfs.github.com/spec/v1\n'):
        raise ValueError('Expected a Git LFS pointer at the pinned publisher raw URL')
    digest=re.search(r'^oid sha256:([0-9a-f]{64})$',text,re.M)
    size=re.search(r'^size ([0-9]+)$',text,re.M)
    if not digest or not size or int(size[1])<1:raise ValueError('Invalid publisher hash/size')
    return digest[1],int(size[1])


def acquire(url,destination,expected_sha,expected_size,*,opener=None):
    """Resume compressed bytes and publish only after full publisher-hash verification."""
    opener=opener or urllib.request.build_opener()
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if destination.stat().st_size!=expected_size or file_sha(destination)!=expected_sha:
            raise ValueError('Existing model differs from publisher; refusing to overwrite it')
        return 'verified_existing_file'
    partial=destination.with_name(destination.name+'.part')
    offset=partial.stat().st_size if partial.exists() else 0
    if offset>expected_size:raise ValueError('Partial checkpoint exceeds publisher size')
    if shutil.disk_usage(destination.parent).free<expected_size-offset+512*1024*1024:
        raise RuntimeError('Insufficient disk space for checkpoint plus512 MiB headroom')
    digest=hashlib.sha256()
    if offset:
        with partial.open('rb') as source:
            while chunk:=source.read(CHUNK):digest.update(chunk)
    if offset<expected_size:
        request=urllib.request.Request(url+f'?p4_download={offset}',headers={
            'Range':f'bytes={offset}-','Accept-Encoding':'identity'})
        with opener.open(request,timeout=120) as response:
            span=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
            if response.status==206:
                if not span or tuple(map(int,span.groups()))!=(offset,expected_size-1,expected_size):
                    raise ValueError('Inconsistent download Content-Range')
            elif response.status!=200 or offset or int(response.headers.get('Content-Length','-1'))!=expected_size:
                raise ValueError('Server did not honor the expected complete/resumed download')
            with partial.open('ab') as target:
                count=offset;next_progress=count+max(1,expected_size//10)
                while count<expected_size:
                    chunk=response.read(min(CHUNK,expected_size-count))
                    if not chunk:raise EOFError('Checkpoint download truncated; partial file retained')
                    target.write(chunk);digest.update(chunk);count+=len(chunk)
                    if count>=next_progress:
                        print(f'Download: {100*count/expected_size:.0f}%',flush=True)
                        next_progress=count+max(1,expected_size//10)
                if response.read(1):raise ValueError('Checkpoint exceeds publisher size')
    if digest.hexdigest()!=expected_sha:raise ValueError('Checkpoint SHA256 differs from publisher; partial file retained')
    # Hard-link publishes without overwriting an existing user checkpoint.
    os.link(partial,destination)
    partial.unlink()
    return 'downloaded_and_publisher_hash_verified'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index',type=Path,default=ROOT/'artifacts/p4/model-index/model-index.json')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'artifacts/p4/complete-model')
    args=parser.parse_args(argv)
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    report={'status':'preparing','engine_integrated':False,'whole_model_inference':False,
            'RAM_saving_during_inference_demonstrated':False}
    try:
        remote=classify_index(json.loads(args.index.read_text()))
        if remote['source'].get('url')!=URL or remote['source'].get('commit')!=COMMIT:
            raise ValueError('Use the inventoried pinned Gemma IQ2 source')
        pointer_url=URL.replace('/resolve/','/raw/')
        print('Reading publisher SHA256 and preparing compressed model:',FILE,flush=True)
        with urllib.request.urlopen(pointer_url,timeout=60) as response: raw_pointer=response.read(8193)
        expected_sha,expected_size=parse_pointer(raw_pointer)
        if expected_size!=remote['source_size_bytes']:raise ValueError('Publisher size differs from indexed model')
        checkpoint=out/FILE
        report['acquisition']=acquire(URL,checkpoint,expected_sha,expected_size)
        with MappedGGUF(checkpoint) as model:
            index=model.index
            if index['metadata_sha256']!=remote['metadata_sha256']:
                raise ValueError('Downloaded GGUF directory differs from the inspected source')
        index.update(source={'local_file':str(checkpoint.resolve()),'url':URL,'commit':COMMIT,
                             'whole_file_sha256':expected_sha,'publisher_hash_verified':True},
                     hash_scope='Full GGUF SHA256 verified against pinned publisher LFS pointer; metadata also hashed.')
        manifest=out/'model-index.json'
        manifest.write_text(json.dumps(index,indent=2,allow_nan=False)+'\n')
        (out/'publisher-lfs-pointer.txt').write_bytes(raw_pointer)
        import fastflow_sdk_fastflowlm as flm
        executable=out/'inspect-compact-model'
        with (out/'compile.log').open('w') as log:
            subprocess.run(['c++','-std=c++20','-O2','-I',str(ROOT/'src/compat'),
                            '-I',str(flm.gemma4e_root()/'src/include'),str(ROOT/'src/compat/p4_inspect_model.cpp'),
                            '-o',str(executable)],check=True,stdout=log,stderr=subprocess.STDOUT)
        inspection=subprocess.run([str(executable),str(checkpoint),str(manifest)],check=True,capture_output=True,text=True)
        report['CPP_compact_mapping']=json.loads(inspection.stdout)
        report.update(status='full_GGUF_verified_and_compact_loader_checked',storage=storage_summary(index),
                      checkpoint=str(checkpoint.resolve()),publisher_SHA256=expected_sha,
                      next_work='Connect the compact views to FastFlowLM allocation/load and NPU consumers for each required format.')
    except BaseException as error:
        report.update(status='failed',error=str(error))
        raise
    finally:
        (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        print('Evidence:',out/'result.json',flush=True)


if __name__=='__main__':main()
