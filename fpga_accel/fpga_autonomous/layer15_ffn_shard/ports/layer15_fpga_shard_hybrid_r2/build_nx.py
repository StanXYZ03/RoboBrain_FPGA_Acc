"""Build the Layer 15 replay against the archived NX compile recipe."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess


HERE = Path(__file__).resolve().parent
WIRE_HEADERS = HERE.parent / 'layer15_fpga_shard_full_r1'
WRAPPERS = ('-Wl,--wrap=cudaLaunchKernel', '-Wl,--wrap=_Z24ggml_cuda_should_use_mmq9ggml_typeill')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def compile_plan(recipe, source, headers, binary):
    cwd = recipe['cwd']
    argv = list(recipe['argv'])
    sources = [i for i, arg in enumerate(argv) if arg.endswith('/ffn_split.cpp')]
    if len(sources) != 1 or not cwd.startswith('/') or not all(argv.count(flag) == 1 for flag in WRAPPERS):
        raise ValueError('expected the archived fixed-MMQ NX build recipe')
    index = sources[0]
    if argv[index + 1] != '-o' or not argv[index + 2].endswith('/ffn_split'):
        raise ValueError('unexpected archived compiler output')
    argv[index:index + 3] = ['-I' + str(headers), str(source), '-o', str(binary)]
    return {'cwd': cwd, 'argv': argv}


def verify_pins(pins):
    observed = {}
    for name, digest in pins.items():
        path = Path(name)
        if path.suffix in ('.gguf', '.f32'):
            continue
        observed[name] = sha(path)
        if observed[name] != digest:
            raise ValueError('archived compile input changed: ' + name)
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe', type=Path, help='archived NX_COMPILE_COMMAND.json')
    parser.add_argument('pins', type=Path, help='archived VERIFIED_SHA256.json')
    parser.add_argument('output', type=Path, help='new directory for this build and its evidence')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    source = HERE / 'paired_layer15.cpp'
    out = args.output.resolve()
    binary = out / 'paired_layer15'
    recipe = json.loads(args.recipe.read_text(encoding='utf-8'))
    pins = json.loads(args.pins.read_text(encoding='utf-8'))
    plan = compile_plan(recipe, source, WIRE_HEADERS, binary)
    local_inputs = [source, *(WIRE_HEADERS / name for name in (
        'hybrid_shard_run.hpp', 'linux_shard_link.hpp', 'shard_link_pipeline.hpp', 'shard_wire.hpp'))]
    out.mkdir()
    save(out / 'COMMAND.json', plan)
    save(out / 'LOCAL_SOURCE_SHA256.json', {str(path): sha(path) for path in local_inputs})
    if args.plan_only:
        return
    if platform.system() != 'Linux' or platform.machine() not in ('aarch64', 'arm64'):
        raise SystemExit('the archived link requires AArch64 Linux on the target NX')
    observed = verify_pins(pins)
    save(out / 'NX_INPUT_SHA256.json', observed)
    with (out / 'compile.log').open('x', encoding='utf-8') as log:
        subprocess.run(plan['argv'], cwd=plan['cwd'], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
    if verify_pins(pins) != observed:
        raise ValueError('archived inputs changed during the build')
    save(out / 'RESULT.json', {'status': 'NX_REPLAY_LINKED', 'binary_sha256': sha(binary), 'gpu_executed': False})


if __name__ == '__main__':
    main()
