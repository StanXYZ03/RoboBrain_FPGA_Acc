"""Repack the frozen GGUF's true NX prefix, preserving every Q8_0 block byte."""

import argparse
import hashlib
import json
from pathlib import Path
import time


PREFIX, TAIL, FULL, WIDTH = 9472, 256, 9728, 2560
BLOCK_BYTES, BLOCK_ELEMENTS = 34, 32
PARTS = ('gate', 'up', 'down')


def file_sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(data)
    return digest.hexdigest()


def split_projection(part, raw):
    if part not in PARTS:
        raise ValueError('unknown FFN projection')
    if len(raw) != FULL * WIDTH // BLOCK_ELEMENTS * BLOCK_BYTES:
        raise ValueError('incorrect original Q8 tensor extent')
    if part != 'down':
        separation = PREFIX * WIDTH // BLOCK_ELEMENTS * BLOCK_BYTES
        return raw[:separation], raw[separation:]
    stride = FULL // BLOCK_ELEMENTS * BLOCK_BYTES
    prefix_row = PREFIX // BLOCK_ELEMENTS * BLOCK_BYTES
    rows = memoryview(raw)
    prefix = b''.join(rows[start:start + prefix_row] for start in range(0, len(raw), stride))
    tail = b''.join(rows[start + prefix_row:start + stride] for start in range(0, len(raw), stride))
    return prefix, tail


def repack(model, manifest_file, destination):
    metadata = json.loads(manifest_file.read_text(encoding='utf-8'))
    if metadata['language_layer'] != 15 or metadata['hidden_channels'] != [PREFIX, FULL]:
        raise ValueError('unexpected layer or partition in the frozen manifest')
    if file_sha(model) != metadata['model_sha256']:
        raise ValueError('unexpected GGUF digest')
    destination.mkdir(exist_ok=False)
    stats = []
    with model.open('rb') as stream:
        for part in PARTS:
            tensor = metadata['source_tensor_meta'][part]
            shape = [FULL, WIDTH] if part == 'down' else [WIDTH, FULL]
            if tensor['type'] != 8 or tensor['shape'] != shape or tensor['name'] != f'blk.15.ffn_{part}.weight':
                raise ValueError('frozen model metadata differs from the compile-time contract')
            start = time.perf_counter_ns()
            stream.seek(tensor['offset'])
            raw = stream.read(tensor['bytes'])
            read = time.perf_counter_ns()
            prefix, tail = split_projection(part, raw)
            if hashlib.sha256(tail).hexdigest() != metadata['files_sha256'][part + '_tail256.q8']:
                raise ValueError(f'{part} suffix does not match the resident FPGA weight image')
            packed = time.perf_counter_ns()
            output = destination / (part + '_prefix9472.q8')
            output.write_bytes(prefix)
            stats.append({'part':part, 'shape': [PREFIX, WIDTH] if part == 'down' else [WIDTH, PREFIX],
                          'prefix_bytes':len(prefix), 'fpga_tail_bytes':len(tail), 'nx_prefix_sha256':file_sha(output),
                          'gguf_read_ns':read - start, 'repack_and_validate_ns':packed - read})
    if file_sha(model) != metadata['model_sha256']:
        raise ValueError('GGUF digest changed while preparing the split')
    receipt = {'status':'Q8_LAYER15_PREFIX_READY', 'model_sha256':metadata['model_sha256'],
               'captured_suffix_manifest_sha256':file_sha(manifest_file), 'projections':stats,
               'weights_uploaded_to_nx_gpu':False, 'weights_uploaded_to_fpga':False}
    with (destination / 'RESULT.json').open('x', encoding='utf-8') as report:
        json.dump(receipt, report, indent=2)
        report.write('\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('gguf', type=Path)
    parser.add_argument('frozen_manifest', type=Path)
    parser.add_argument('output_directory', type=Path)
    args = parser.parse_args()
    repack(args.gguf, args.frozen_manifest, args.output_directory)


if __name__ == '__main__':
    main()
