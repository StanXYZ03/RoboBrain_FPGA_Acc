"""Build the portable link and check captured request and response streams."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


PORT = Path(__file__).resolve().parent
ROOT = PORT.parents[1]
CAPTURES = ROOT / 'runs/layer15_link_capture_geometry_r1'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    result_dir = ROOT / f'runs/layer15_cosim_payload_r{args.attempt}'
    result_dir.mkdir()
    env = dict(os.environ, TEMP=str(result_dir), TMP=str(result_dir))
    source = PORT / 'test_shard_link_payload.cpp'
    executable = result_dir / 'test_shard_link_payload.exe'
    commands = [
        ['g++', '-std=c++14', '-O2', '-Wall', '-Wextra', '-Werror', str(source), '-o', str(executable)]
    ]
    pins = json.loads((CAPTURES / 'RESULT.json').read_bytes())['output_sha256']
    sources = [source, PORT / 'shard_link_payload.hpp',
               PORT.parent / 'layer15_fpga_shard_full_r1/shard_wire.hpp',
               PORT.parent / 'layer15_fpga_shard_full_r1/shard_link_pipeline.hpp']
    for case in ('vsr-zs-train-2930', 'vsr-zs-train-3344'):
        files = [CAPTURES / f'{case}_{suffix}.bin' for suffix in ('batch', 'expected_reply')]
        for f in files:
            if sha(f) != pins[f.name]:
                raise ValueError(f'captured fixture differs from its manifest: {f}')
        sources.extend(files)
        commands.append([str(executable), *(str(f) for f in files)])
    expected = ['', 'rows=40 exact_batches=10 late_failures_rejected=4',
                'rows=48 exact_batches=10 late_failures_rejected=4']
    logs = []
    for index, (command, line) in enumerate(zip(commands, expected)):
        run = subprocess.run(command, env=env, capture_output=True, text=True, timeout=100)
        log = result_dir / f'step{index}.log'
        log.write_text(run.stdout + run.stderr, encoding='utf-8')
        if run.returncode or run.stdout.strip() != line:
            raise RuntimeError(f'payload regression failed: {log}')
        logs.append(run.stdout.strip())
    digest = {p.relative_to(ROOT).as_posix(): sha(p) for p in sources}
    result = {'status': 'PORTABLE_FP32_PAYLOAD_PASS', 'exact_batches': 20, 'late_failures_rejected': 8,
              'commands_run': commands, 'source_and_fixture_sha256': digest, 'log': logs[1:]}
    (result_dir / 'RESULT.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for line in logs[1:]:
        print(line)


if __name__ == '__main__':
    main()
