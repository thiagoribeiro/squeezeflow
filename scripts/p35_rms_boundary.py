#!/usr/bin/env python3
"""Replay the first shadow divergence and measure its input RMS arithmetic."""
import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import types

ROOT=Path(__file__).resolve().parents[1]
os.environ.update(NPU_RUNTIME='hrx',NPU_CACHE_HOME=str(ROOT/'artifacts/npu-cache'),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
from ml_dtypes import bfloat16
from aie.iron.device import NPU2
from aie.iron.kernels import FLM_GEMMA4_E2B_DECODE
import aie.utils as utils
from iron.operators.flm.layer.op import DecodeLayer
from iron.operators.flm.layer import reference
from iq2.layer_operator import IQ2DecodeLayer
from iq2.rms_boundary import RMSProbe,ExperimentalRMSLayer,directory
from iq2.layer_checks import check_outputs,official_limits
from p2_npu import buffer_arguments
from p35_shadow_run import validate_shadow,layer_contract


def padded_arrays(op,sources):
    arrays={}
    for operand in op.buffers:
        src=np.ascontiguousarray(sources[operand.name]).reshape(-1)
        dst=np.zeros(operand.host_shape,operand.host_dtype).reshape(-1)
        if src.size>dst.size:
            if operand.name!='x' or np.any(src[dst.size:].view(np.uint16)):
                raise ValueError('Cannot trim nonzero/unexpected engine padding: '+operand.name)
            src=src[:dst.size]
        dst[:src.size].view(np.uint8)[:]=src.view(np.uint8)
        arrays[operand.name]=dst.reshape(operand.host_shape)
    return arrays


def counterfactual_input_norm(dims,sources,context,max_l,captured_stock):
    """Host analysis only: can one near-boundary norm element explain the output?

    These changed activations never become device inputs or acceptance targets.
    The target remains the original, unmodified CPU reference/vendor capture.
    """
    from aie.utils.aie2p_emulation import f32,fmul,fast_rsqrt,tree_sum,round_bf16
    x=sources['x'][:1536].astype(np.float64)
    weights=sources['rms'][:1536].astype(np.float64)
    original=reference.rms_norm(x,weights)
    scale=fast_rsqrt(f32(fmul(tree_sum(x*x,16),np.float32(1/1536))+np.float32(1e-6)))
    candidates={}
    for delta in (-4,-2,-1,1,2,4):
        nearby=np.array(int(scale.view(np.uint32))+delta,np.uint32).view(np.float32)
        row=round_bf16(fmul(f32(x*weights),nearby))
        for index in np.flatnonzero(row!=original):
            candidates[int(index),int(reference.to_bf16(row[index]).item())]=float(row[index])
    if len(candidates)>16: return {'status':'too_many_candidates','count':len(candidates)}
    matches=[]
    for (index,bits),value in candidates.items():
        namespace=dict(reference.__dict__)
        for key,function in reference.__dict__.items():
            if isinstance(function,types.FunctionType) and function.__module__==reference.__name__:
                clone=types.FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)
                clone.__kwdefaults__=function.__kwdefaults__
                namespace[key]=clone
        calls=[0]

        def changed_norm(x,w):
            row=reference.rms_norm(x,w)
            calls[0]+=1
            if calls[0]==1: row[index]=value
            return row

        namespace['rms_norm']=changed_norm
        result=namespace['reference'](dims,*(sources[n] for n in ('x','proj','rms','rope_rms','kv')),context,max_l)
        if all(np.array_equal(a,b) for a,b in zip(result,captured_stock)):
            matches.append({'index':index,'CPU_bits':int(reference.to_bf16(original[index]).item()),
                            'changed_bits':bits,'CPU_value':float(original[index]),'changed_value':value,
                            'complete_x_and_KV_equal_recorded_stock':True})
    return {'status':'counterfactual_only','tested_candidates':len(candidates),'matches':matches,
            'limits':'Does not measure the NPU intermediate or establish the exact rounding operation; no device input/target was changed.'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--compile-only',action='store_true')
    args=parser.parse_args(argv)
    source=args.run.resolve()
    out=ROOT/'artifacts/p3/rms-boundary'/dt.datetime.now(dt.timezone.utc).strftime('run-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    report={'status':'preparing','hardware_dispatch':False,'engine_passthrough_accepted':False,
            'engine_IQ2_enabled':False,'experimental_candidate':True,'builds':{},'probes':{},'layers':{},
            'limits':['Only a captured layer is replayed; this cannot approve the engine.',
                      'CPU target and bit gates stay unchanged; no index-specific activation patch is executed on NPU.',
                      'No speed/RAM claim; installed SDK and existing layer/bundles stay unchanged.']}
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

    def save(): (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')

    def run(op,arrays):
        tensors={}
        for b in op.buffers:
            tensor=utils.DEFAULT_TENSOR_CLASS(b.host_shape,dtype=b.host_dtype)
            tensor.numpy_view().view(np.uint8).reshape(-1)[:]=arrays[b.name].view(np.uint8).reshape(-1)
            tensors[b.name]=tensor
        parameters={'context_len':metadata['context_len'],'max_l':metadata['max_l']} if 'kv' in arrays else {}
        op(*buffer_arguments(op,tensors),**parameters)
        report['hardware_dispatch']=True
        return {n:tensors[n].numpy().copy().reshape(-1) for n in ('x','kv') if n in tensors} if parameters else tensors['output'].numpy().copy().reshape(-1)

    try:
        source_report=json.loads((source/'result.json').read_text())
        if (source_report['status']!='shadow_diagnosis_complete' or not source_report['hardware_dispatch']
                or source_report.get('engine_IQ2_enabled') is not False):
            raise ValueError('Require a completed native shadow diagnosis')
        for name,entry in source_report['files'].items():
            if sha(source/name)!=entry['sha256']: raise ValueError('Captured file changed: '+name)
        config=json.loads((ROOT/'artifacts/models/models/Gemma4-Open-E2B-IT-NPU2/config.json').read_text())
        shadow=json.loads((source/'shadow/result.json').read_text())
        finding=validate_shadow(shadow,*layer_contract(config))
        if finding['assessment']!='layer_difference_found': raise ValueError('Require a first layer difference')
        capture=source/'shadow/first-layer-difference'
        metadata=json.loads((capture/'metadata.json').read_text())
        names={0:'swa',1:'global',2:'swa_skip',3:'global_skip'}
        kind=names[metadata['layer_type_code']]
        report.update(source_run=str(source),metadata=metadata,official_limits=official_limits())
        sources={n:np.fromfile(capture/f,np.uint16).view(bfloat16) for n,f in
                 [('x','x.u16'),('proj','proj.bin'),('rms','rms.u16'),('rope_rms','rope_rms.u16'),('kv','kv.u16')]}
        dims=DecodeLayer(geometry=FLM_GEMMA4_E2B_DECODE,layer_type=kind).dims
        expected_x,expected_kv=reference.reference(dims,*(sources[n] for n in ('x','proj','rms','rope_rms','kv')),metadata['context_len'],metadata['max_l'])
        vendor=[np.fromfile(capture/('vendor-'+n+'.u16'),np.uint16) for n in ('x','kv')]
        report['recorded_vendor_vs_CPU_bits_equal']=all(np.array_equal(a,b) for a,b in zip(vendor,(expected_x,expected_kv)))
        recorded={arm:tuple(np.fromfile(capture/(arm+'-'+n+'.u16'),np.uint16) for n in ('x','kv')) for arm in ('stock','mixed')}
        report['input_norm_counterfactual']=counterfactual_input_norm(dims,sources,metadata['context_len'],metadata['max_l'],recorded['stock'])
        expected_norm=reference.rms_norm(sources['x'][:1536].astype(np.float64),sources['rms'][:1536].astype(np.float64))
        expected_bits=reference.to_bf16(expected_norm)
        np.savez_compressed(out/'CPU-reference.npz',x=expected_x,kv=expected_kv,input_norm=expected_bits)
        paths=[Path(__file__),ROOT/'src/iq2/rms_boundary.py',ROOT/'src/iq2/layer_operator.py',
               Path(reference.__file__),directory()/'rms_norm.h',directory()/'decode_rms_residual.cc',
               directory().parent/'common/scalar_f32.h',directory().parent/'common/f32_split.h']
        report['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in paths}
        operators={}
        with utils.set_current_device(NPU2()):
            for variant in ('sdk','expression'): operators['probe-'+variant]=RMSProbe(variant=variant)
            operators.update(stock=DecodeLayer(geometry=FLM_GEMMA4_E2B_DECODE,layer_type=kind),
                             mixed=IQ2DecodeLayer(geometry=FLM_GEMMA4_E2B_DECODE,layer_type=kind),
                             expression=ExperimentalRMSLayer(geometry=FLM_GEMMA4_E2B_DECODE,layer_type=kind))
            for name,op in operators.items():
                # Validate the real capture's ABI and padding before any native run.
                if name.startswith('probe-'):
                    padded_arrays(op,{'x':sources['x'][:1536],'weights':sources['rms'][:1536],'output':np.zeros(1552,bfloat16)})
                else:
                    padded_arrays(op,sources)
                print('compile',name,flush=True)
                with (out/(name+'-build.log')).open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log): built=op.compile()
                report['builds'][name]={'image':str(built.image),'sha256':sha(built.image)}
                save()
            if args.compile_only:
                report['status']='compiled_without_native_dispatch'
                return
            if not Path('/dev/accel/accel0').is_char_device(): raise RuntimeError('Run in the host terminal with /dev/accel/accel0')
            for name,op in operators.items():
                for repeat in range(2):
                    label=name+'-'+str(repeat)
                    print('check',label,flush=True)
                    if name.startswith('probe-'):
                        arrays=padded_arrays(op,{'x':sources['x'][:1536],'weights':sources['rms'][:1536],'output':np.zeros(1552,bfloat16)})
                        result=run(op,arrays).view(np.uint16)
                        indices=np.flatnonzero(result[16:]!=expected_bits)
                        report['probes'][label]={'input_norm_bits_equal_CPU':not indices.size,'mismatched_elements':int(indices.size),
                            'first_indices':indices[:16].tolist(),'scale_fp32_bits':int(result[:2].copy().view(np.uint32)[0]),
                            'first_values':[{'index':int(i),'CPU_bits':int(expected_bits[i]),'actual_bits':int(result[16+i])} for i in indices[:16]]}
                        np.save(out/(label+'.npy'),result)
                    else:
                        actual=run(op,padded_arrays(op,sources))
                        full_x=sources['x'].view(np.uint16).copy()
                        full_x[:actual['x'].size]=actual['x'].view(np.uint16)
                        if np.any(actual['kv'][sources['kv'].size:].view(np.uint16)):
                            raise AssertionError('Layer wrote padded KV tail')
                        actual_kv=actual['kv'][:sources['kv'].size].view(np.uint16)
                        row={'x_bits_equal_CPU':bool(np.array_equal(full_x,expected_x)),
                             'kv_bits_equal_CPU':bool(np.array_equal(actual_kv,expected_kv)),
                             'x_mismatched_elements':int(np.count_nonzero(full_x!=expected_x)),
                             'kv_mismatched_elements':int(np.count_nonzero(actual_kv!=expected_kv))}
                        if name in recorded:
                            row['x_bits_equal_recorded_same_implementation']=bool(np.array_equal(full_x,recorded[name][0]))
                            row['kv_bits_equal_recorded_same_implementation']=bool(np.array_equal(actual_kv,recorded[name][1]))
                        try: row['official_CPU_errors']=check_outputs(dims,metadata['context_len'],metadata['max_l'],full_x,actual_kv,expected_x,expected_kv)
                        except AssertionError as error: row['official_CPU_error']=str(error)
                        report['layers'][label]=row
                        np.savez_compressed(out/(label+'.npz'),x=full_x,kv=actual_kv)
                    save()
        report['status']='rms_boundary_diagnosis_complete_engine_still_rejected'
        print('RMS probes:',report['probes'],flush=True)
        print('Layer comparison:',report['layers'],flush=True)
    except BaseException as error:
        report.update(status='failed',error=str(error))
        (out/'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        save()
        print('Evidence:',out/'result.json',flush=True)


if __name__=='__main__': main()
