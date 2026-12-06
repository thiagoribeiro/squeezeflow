#!/usr/bin/env python3
"""Locate the first real-layer or runlist difference; private buffers, Q4NX only."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import p0_baseline as baseline
from p0_gemma_compare import memory_budget


def layer_contract(config):
    if config['hidden_size'] != 1536 or config['num_hidden_layers'] != 35:
        raise ValueError('Requires the audited Gemma E2B geometry')
    non_skip = 35 - config['num_kv_shared_layers']
    types = [int((i+1)%5 == 0) | (2 if i>=non_skip else 0) for i in range(35)]
    last_global = max(i for i in range(non_skip) if types[i] == 1)
    last_swa = max(i for i in range(non_skip) if types[i] == 0)
    caches = [((last_global if t&1 else last_swa) if t&2 else i) for i,t in enumerate(types)]
    return types,caches


def validate_shadow(report, types, caches, *, expected_config=None):
    """Keep layer mismatches distinct from real-runlist mismatches and incomplete probes."""
    status = report.get('status')
    if (status not in ('layer_difference_found','runlist_difference_found','no_difference_in_probed_steps')
            or report.get('IQ2_enabled') is not False or report.get('engine_passthrough_accepted') is not False):
        raise ValueError('Missing diagnostic-only provenance or completed assessment')
    steps = report.get('steps',[])
    config = report.get('probe_config',{'target_trial':1,'max_steps':4,'include_stock':True,'rms_variant':'sdk'})
    if (not 1 <= config['target_trial'] <= 10 or not 1 <= config['max_steps'] <= 31
            or type(config['include_stock']) is not bool
            or (config['rms_variant'],config['include_stock']) not in (('sdk',True),('expression',False))):
        raise ValueError('Invalid shadow probe configuration')
    if expected_config is not None and config != expected_config:
        raise ValueError('Recorded probe configuration differs from the requested build/trial')
    pairs = ('vendor_vs_stock','vendor_vs_mixed','stock_vs_mixed') if config['include_stock'] else ('vendor_vs_mixed',)
    dispatches = 3 if config['include_stock'] else 2
    if not 1 <= len(steps) <= config['max_steps']: raise ValueError('Invalid completed probe step count')
    if status == 'no_difference_in_probed_steps' and len(steps) != config['max_steps']:
        raise ValueError('All requested steps must finish before reporting no difference')
    total = 0
    first_difference = None

    def exact(comparison):
        count = comparison['mismatched_elements']
        if count < 0 or comparison['bits_equal'] != (count == 0):
            raise ValueError('Inconsistent bit comparison')
        return count == 0

    for number,step in enumerate(steps,1):
        if (step['step'] != number or step.get('request_trial') != config['target_trial']
                or step['context_len'] != steps[0]['context_len']+number-1
                or step['max_l'] != 4096): raise ValueError('Nonconsecutive shadow contexts/steps')
        rows = step.get('layers',[])
        if not 1 <= len(rows) <= len(types): raise ValueError('Missing shadow layers')
        for index,row in enumerate(rows):
            if (row['index'] != index or row['type'] != types[index] or row['cache_index'] != caches[index]
                    or row['dispatches_completed'] != dispatches): raise ValueError('Layer type/cache/order/dispatch mismatch')
            if not config['include_stock'] and ('vendor_vs_stock' in row or 'stock_vs_mixed' in row):
                raise ValueError('Unexpected stock-control comparisons in corrected candidate probe')
            results = [exact(row[pair][operand]) for pair in pairs for operand in ('x','kv')]
            total += dispatches
            if not all(results):
                if first_difference is not None: raise ValueError('Probe continued after its first difference')
                first_difference = {'step':number,'index':index,'type':types[index]}
                if (status != 'layer_difference_found' or number != len(steps) or index != len(rows)-1
                        or report.get('first_difference') != row or 'actual_runlist_vs_shadow_vendor' in step):
                    raise ValueError('Invalid first layer difference boundary')
        if first_difference:
            continue
        if len(rows) != len(types): raise ValueError('Layer scan stopped without a difference')
        runlist = step['actual_runlist_vs_shadow_vendor']
        if runlist['context_len'] != step['context_len']: raise ValueError('Mismatched runlist context')
        cache_rows = runlist['kv']
        if len(cache_rows) != len(set(caches)) or {row['cache_index'] for row in cache_rows} != set(caches):
            raise ValueError('Runlist comparison omitted or duplicated a KV cache')
        results = [exact(runlist['x']), *[exact(row['comparison']) for row in cache_rows]]
        if not all(results):
            if status != 'runlist_difference_found' or number != len(steps):
                raise ValueError('Invalid first runlist difference boundary')
            first_difference = {'step':number,'stage':'runlist'}
    if (status != 'no_difference_in_probed_steps') != (first_difference is not None):
        raise ValueError('Assessment does not match recorded bit comparisons')
    return {'assessment':status,'probed_decode_steps':len(steps),'completed_private_layer_dispatches':total,
            'first_difference':first_difference,'engine_passthrough_accepted':False}


def collect_engine(bundle, out, *, target_trial=1, max_steps=4):
    return baseline.main(['--model','gemma4-open-it:e2b','--model-extension',str(bundle/'extension.json'),
                          '--iterations',str(target_trial),'--max-tokens',str(max_steps+1),'--context','2048','--skip-pull','--logprobs',
                          '--output-dir',str(out/'engine')], diagnostic_only=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-root',type=Path,default=ROOT/'artifacts/p3/engine-shadow')
    parser.add_argument('--target-trial',type=int,default=1)
    parser.add_argument('--max-steps',type=int,default=4)
    args = parser.parse_args(argv)
    if not 1 <= args.target_trial <= 10 or not 1 <= args.max_steps <= 31:
        parser.error('Require target-trial in1..10 and max-steps in1..31')
    base = args.build_root.resolve()
    out = base / dt.datetime.now(dt.timezone.utc).strftime('run-%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True)
    report = {'status':'preparing','hardware_dispatch':False,'engine_passthrough_accepted':False,
              'engine_IQ2_enabled':False,'performance_comparison_valid':False,
              'limits':['A selected measured trial after warmup, with debug dispatch/copy overhead.',
                        'Shadow layers use private x/KV; real model weights remain Q4NX.',
                        'No relaxed numerical gates or full-model acceptance.']}
    previous = {key:os.environ.get(key) for key in ('FLM_P35_CAPTURE_DIR','FLM_P35_SHADOW_DIR',
                                                   'FLM_P35_SHADOW_TRIAL','FLM_P35_SHADOW_STEPS')}
    try:
        if not Path('/dev/accel/accel0').is_char_device(): raise RuntimeError('Run in the host terminal with /dev/accel/accel0')
        build = json.loads((base / 'build.json').read_text())
        if build['status'] != 'extension_built' or not build.get('shadow_diagnostic'):
            raise ValueError('Build the shadow diagnostic first')
        if Path(build['bundle']).resolve().parent != base: raise ValueError('Build root differs from its bundle')
        rms_variant = build.get('rms_variant','sdk')
        expected_config = {'target_trial':args.target_trial,'max_steps':args.max_steps,
                           'include_stock':rms_variant=='sdk','rms_variant':rms_variant}
        report['probe_config'] = expected_config
        sha = lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for group in ('source_sha256','protected_after'):
            for name,digest in build[group].items():
                if sha(ROOT / name) != digest: raise ValueError('Source/protected artifact changed: '+name)
        for key in ('library','staged_layer_image'):
            if sha(build[key]) != build[key+'_sha256']: raise ValueError('Diagnostic binary changed: '+key)
        for image in build['shadow_images'].values():
            if sha(image['path']) != image['sha256']: raise ValueError('Shadow image changed')
        bundle = Path(build['bundle'])
        catalog = json.loads((bundle / 'catalog/model-list.json').read_text())['models']['gemma4-open-it']['e2b']
        report['memory_budget'] = memory_budget(baseline.counters('/proc/meminfo',{'MemAvailable'})['MemAvailable'],catalog['footprint'])
        (out / 'build-snapshot.json').write_text(json.dumps(build,indent=2)+'\n')
        os.environ.update(FLM_P35_CAPTURE_DIR=str(out/'capture'),FLM_P35_SHADOW_DIR=str(out/'shadow'),
                          FLM_P35_SHADOW_TRIAL=str(args.target_trial),FLM_P35_SHADOW_STEPS=str(args.max_steps))
        collect_engine(bundle, out,target_trial=args.target_trial,max_steps=args.max_steps)
        engine = json.loads((out/'engine/result.json').read_text())
        if (engine['status'] != 'pass' or engine.get('diagnostic_only') is not True
                or engine.get('performance_comparison_valid') is not False or engine['iterations'] != args.target_trial
                or engine['max_tokens'] != args.max_steps+1
                or not engine['extension']['mapped_by_server']
                or engine['extension']['library_sha256'] != build['library_sha256']):
            raise ValueError('Diagnostic server did not finish with the selected extension mapped')
        config = json.loads((ROOT/'artifacts/models/models/Gemma4-Open-E2B-IT-NPU2/config.json').read_text())
        types,caches = layer_contract(config)
        shadow = json.loads((out/'shadow/result.json').read_text())
        report['diagnosis'] = validate_shadow(shadow,types,caches,expected_config=expected_config)
        report['files'] = {str(p.relative_to(out)):{'bytes':p.stat().st_size,'sha256':sha(p)}
                           for p in (out/'shadow').rglob('*') if p.is_file()}
        report.update(status='shadow_diagnosis_complete',hardware_dispatch=True,library_sha256=build['library_sha256'])
        print('Diagnosis:',report['diagnosis'],flush=True)
    except BaseException as error:
        report.update(status='failed',error=str(error))
        (out/'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        for key,value in previous.items():
            if value is None: os.environ.pop(key,None)
            else: os.environ[key]=value
        (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        print('Evidence:',out/'result.json',flush=True)


if __name__ == '__main__': main()
