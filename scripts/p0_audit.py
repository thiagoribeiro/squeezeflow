#!/usr/bin/env python3
"""Collect read-only P0 evidence; use the host terminal for full visibility."""

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError as exc:
        return {"unavailable": str(exc)}


def memory():
    result = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        if key in {'MemTotal', 'MemFree', 'MemAvailable', 'Cached', 'Buffers',
                   'SReclaimable', 'SwapTotal', 'SwapFree'}:
            result[key + '_KiB'] = int(value.split()[0])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    now = dt.datetime.now(dt.timezone.utc)
    out = args.output or ROOT / 'artifacts/p0' / now.strftime('%Y%m%dT%H%M%S.%fZ')
    out.mkdir(parents=True, exist_ok=False)
    commands = {}
    environment = dict(os.environ, FLM_DISABLE_UPDATE_CHECK='1')

    def run(name, command, timeout=20):
        if not shutil.which(command[0]):
            commands[name] = {'command': command, 'status': 'missing_executable'}
            return
        try:
            p = subprocess.run(command, text=True, capture_output=True,
                               timeout=timeout, env=environment, check=False)
            stdout, stderr = p.stdout, p.stderr
            result = {'command': command, 'exit_code': p.returncode,
                      'status': 'ok' if p.returncode == 0 else 'failed'}
        except subprocess.TimeoutExpired as exc:
            def decode(value):
                return value.decode(errors='replace') if isinstance(value, bytes) else value or ''
            stdout, stderr = decode(exc.stdout), decode(exc.stderr)
            result = {'command': command, 'status': 'timeout', 'timeout_s': timeout}
        except OSError as exc:
            stdout, stderr = '', str(exc)
            result = {'command': command, 'status': 'execution_error'}
        (out / (name + '.stdout.txt')).write_text(stdout)
        (out / (name + '.stderr.txt')).write_text(stderr)
        result.update(stdout_file=name + '.stdout.txt', stderr_file=name + '.stderr.txt')
        # Preserve raw evidence; some utilities return zero even with device errors.
        if name in {'flm_validate', 'fastflow_probe', 'fastflow_doctor'}:
            try:
                result['report'] = json.loads(stdout)
            except json.JSONDecodeError:
                result['json_unavailable'] = True
        commands[name] = result

    before = memory()
    run('uname', ['uname', '-a'])
    run('pci', ['lspci', '-nnk'])
    run('packages', ['pacman', '-Q', 'fastflowlm', 'xrt', 'xrt-plugin-amdxdna', 'linux'])
    run('python', [sys.executable, '--version'])
    run('flm_version', ['flm', '--version'])
    run('flm_validate', ['flm', 'validate', '--json'])
    run('xrt', ['xrt-smi', 'examine'])
    # Process names only: command lines can contain credentials or private prompts.
    run('processes', ['ps', '-eo', 'pid,ppid,comm,rss,%mem', '--sort=-rss'])
    run('swap_activity', ['vmstat', '1', '3'])
    run('sdk_packages', [sys.executable, '-m', 'pip', 'freeze', '--all'])
    run('fastflow_version', ['fastflow', 'version', '--json'])
    run('fastflow_probe', ['fastflow', 'probe', '--json'])
    run('fastflow_doctor', ['fastflow', 'doctor', '--json'])

    models = []
    for base in [Path.home() / '.config/flm/models', ROOT / 'artifacts/models']:
        if base.exists():
            for path in sorted(base.rglob('*.q4nx')):
                models.append({'path': str(path), 'bytes_on_disk': path.stat().st_size})
    device_nodes = sorted(str(p) for p in Path('/dev/accel').glob('accel*'))
    summary = {
        'created_at_utc': now.isoformat(),
        'schema_version': 1,
        'python_executable': sys.executable,
        'memory_before': before,
        'memory_after': memory(),
        'memory_pressure': read('/proc/pressure/memory'),
        'process_1': read('/proc/1/comm'),
        'visibility_note': 'Process and /dev visibility may be restricted by this session; '
                           'host memory counters do not identify hidden processes.',
        'device_nodes': device_nodes,
        'sysfs': {name: read('/sys/class/accel/accel0/device/' + name)
                  for name in ['vendor', 'device', 'revision', 'fw_version', 'vbnv']},
        'driver_srcversion': read('/sys/module/amdxdna/srcversion'),
        'driver_parameters': {name: read('/sys/module/amdxdna/parameters/' + name)
                              for name in ['tdr_timeout_ms', 'aie2_max_col']},
        'bios': {name: read('/sys/class/dmi/id/' + name)
                 for name in ['product_name', 'bios_version']},
        'installed_model_files': models,
        'commands': commands,
        'p0_gate': 'pending: no baseline or successful NPU dispatch is asserted by this collector',
    }
    (out / 'audit.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(out / 'audit.json')
    print('MemAvailable: %.2f GiB' % (before['MemAvailable_KiB'] / 1024**2))
    print('Visible NPU nodes:', ', '.join(device_nodes) or 'none')
    print('P0 gate remains pending until the NPU self-test and Q4NX baseline pass.')


if __name__ == '__main__':
    main()
