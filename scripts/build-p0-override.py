#!/usr/bin/env python3
"""Compile and bundle the unmodified official Gemma 4 GEMM/dequant override."""

import argparse
import difflib
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def traced_override(source, directory):
    """Add one completion marker per synchronous operator, preserving dispatch."""
    raw = source.read_bytes()
    blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    if blob != 'accab3d23b30ef0d416e1bd33fd263b11d2dd478':
        raise RuntimeError('The official override differs from the audited SDK 0.1.0 source')
    original = raw.decode()
    text = original.replace('#include <cstdint>', '#include <atomic>\n#include <cstdint>', 1)
    replacements = {
        '  return operator_for(S().dequant, file)(\n'
        '      at_offset(quantized, weight.offset + offset), out);':
        '  const auto result = operator_for(S().dequant, file)(\n'
        '      at_offset(quantized, weight.offset + offset), out);\n'
        '  static std::atomic<bool> traced{false};\n'
        '  if (!traced.exchange(true))\n'
        '    header_print("P0", "IRON_DEQUANT_RETURN state=" + std::to_string(static_cast<int>(result)));\n'
        '  return result;',
        '  return gemm(shape.L_padded, weight.attn_q.shape[0], weight.attn_q.shape[1])(\n'
        '      buffers->hidden_state_buffer, qkv, buffers->q_buffer);':
        '  const auto result = gemm(shape.L_padded, weight.attn_q.shape[0], weight.attn_q.shape[1])(\n'
        '      buffers->hidden_state_buffer, qkv, buffers->q_buffer);\n'
        '  static std::atomic<bool> traced{false};\n'
        '  if (!traced.exchange(true))\n'
        '    header_print("P0", "IRON_Q_PROJ_RETURN state=" + std::to_string(static_cast<int>(result)));\n'
        '  return result;',
    }
    for old, new in replacements.items():
        if text.count(old) != 1:
            raise RuntimeError('Could not locate the audited synchronous dispatch expression')
        text = text.replace(old, new, 1)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / 'p0_iron_overrides.hpp'
    target.write_text(text)
    (directory / 'override.diff').write_text(''.join(difflib.unified_diff(
        original.splitlines(True), text.splitlines(True),
        fromfile='SDK-0.1.0/overrides.hpp', tofile='p0_iron_overrides.hpp')))
    return target


def stop_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--operators-only', action='store_true')
    parser.add_argument('--trace-hooks', action='store_true',
                        help='log the first completed dequant and Q GEMM dispatch for P0 evidence')
    parser.add_argument('--stock', action='store_true',
                        help='build original operators with the same host compiler into stock-bundle')
    args = parser.parse_args()
    if args.stock and (args.trace_hooks or args.operators_only):
        parser.error('--stock cannot be combined with --trace-hooks or --operators-only')
    if version('fastflow-sdk') != '0.1.0':
        raise RuntimeError('P0 requires the pinned fastflow-sdk==0.1.0')
    import fastflow_sdk_compiler as compiler
    import fastflow_sdk_fastflowlm as flm
    import fastflow_sdk_runtime as runtime

    out = ROOT / 'artifacts/p0/gemma4-gemm-dequant'
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'artifacts/upstream-sources/FastFlow-SDK/examples/iron/gemma4_gemm_dequant'
    compat = ROOT / 'src/compat'
    header = '' if args.stock else 'overrides.hpp'
    includes = [] if args.stock else [source, Path(compiler.__file__).parent / 'include']
    if args.trace_hooks:
        generated = traced_override(source / 'overrides.hpp', out / 'trace-includes')
        header = generated.name
        includes.insert(0, generated.parent)
    env = dict(os.environ, NPU_CACHE_HOME=str(ROOT / 'artifacts/npu-cache'),
               CARGO_HOME=str(ROOT / 'artifacts/cargo'), FLM_DISABLE_UPDATE_CHECK='1',
               NPU_RUNTIME='hrx', OMP_NUM_THREADS='2')
    result_path = out / ('stock-build.json' if args.stock else 'result.json')
    log_prefix = 'stock-' if args.stock else ''
    bundle = out / 'stock-bundle' if args.stock else out / 'engine/bundle'
    assets = flm.xclbin_path() / 'xclbins/Gemma4-E2B-IT-NPU2' if args.stock else out / 'xclbins/Gemma4-E2B-IT-NPU2'
    report = {'status': 'running', 'hardware_dispatch': False,
              'variant': 'stock' if args.stock else 'iron',
              'trace_hooks': args.trace_hooks, 'bundle': str(bundle), 'stages': {}}

    def stage(name, command, timeout):
        log_path = out / (log_prefix + name + '.log')
        print(name + ': ' + str(log_path), flush=True)
        started = time.monotonic()
        entry = {'command': command}
        try:
            with log_path.open('w') as log:
                p = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    entry['exit_code'] = p.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    entry['status'] = 'timeout'
                    stop_process_group(p)
                    raise RuntimeError(name + ' timed out; its process group was stopped')
                except BaseException:
                    stop_process_group(p)
                    raise
            if entry['exit_code']:
                lines = log_path.read_text(errors='replace').splitlines()
                errors = [line for line in lines if 'error:' in line or 'CMake Error' in line
                          or 'undefined reference' in line or 'fatal error' in line]
                excerpt = '\n'.join(errors[-6:] if errors else lines[-12:])
                entry['diagnostic_excerpt'] = excerpt
                raise RuntimeError(name + ' failed:\n' + excerpt + '\nSee ' + str(log_path))
        finally:
            entry['elapsed_s'] = time.monotonic() - started
            report['stages'][name] = entry
            result_path.write_text(json.dumps(report, indent=2) + '\n')

    try:
        if not args.stock:
            stage('operators', [sys.executable, str(source / 'build.py'),
                               str(flm.xclbin_path() / 'xclbins'), str(out)], 900)
        if not args.operators_only:
            stage('configure', ['cmake', '-S', str(flm.gemma4e_root()),
                '-B', str(out / 'engine'), '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
                '-DFASTFLOW_SDK_ROOT=' + str(runtime.package_root()),
                '-DFLM_ENGINE_LIB_DIR=' + str(flm.engine_lib_dir()),
                '-DFLM_IRON_INCLUDE_DIRS=' + ';'.join(map(str, includes)),
                '-DFLM_EXTENSION_ENGINE_HEADER=' + header,
                '-DFLM_OVERRIDE_FLAGS=-include "' + str(compat / 'p0_sdk_includes.hpp') + '"',
                '-DFLM_EXTENSION_BUNDLE_DIR=' + str(bundle),
                '-DFLM_GEMMA4_XCLBIN_DIR=' + str(assets)], 120)
            stage('extension', ['cmake', '--build', str(out / 'engine'), '--parallel', '2'], 1800)
        report['status'] = ('stock_extension_built' if args.stock else
                            'operators_compiled' if args.operators_only else 'extension_built')
        cache = (out / 'engine/CMakeCache.txt').read_text() if (out / 'engine/CMakeCache.txt').exists() else ''
        for line in cache.splitlines():
            if line.startswith('CMAKE_CXX_COMPILER:FILEPATH='):
                compiler_path = line.split('=', 1)[1]
                report['host_compiler'] = subprocess.check_output([compiler_path, '--version'], text=True).splitlines()[0]
                report['host_compiler_path'] = compiler_path
                break
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        result_path.write_text(json.dumps(report, indent=2) + '\n')
        print('Evidence:', result_path, flush=True)


if __name__ == '__main__':
    main()
