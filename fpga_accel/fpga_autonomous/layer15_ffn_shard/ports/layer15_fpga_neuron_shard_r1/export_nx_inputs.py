import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile


HIDDEN = 9728
SHARD = 256
QK = 32
BLOCK = 34
WIDTH = 2560


def digest(data):
    return hashlib.sha256(data).hexdigest()


def model_digest(model_path):
    sha = hashlib.sha256()
    with model_path.open('rb') as source:
        for block in iter(lambda: source.read(8 << 20), b''):
            sha.update(block)
    return sha.hexdigest()


def weights(model_path, parts):
    projected = WIDTH // QK * BLOCK
    down_stride = HIDDEN // QK * BLOCK
    files = {}
    with model_path.open('rb') as model:
        for projection in ('gate', 'up'):
            tensor = parts[projection]
            if tensor['shape'] != [WIDTH, HIDDEN] or tensor['type'] != 8:
                raise ValueError('original Q8 projection shape changed')
            model.seek(tensor['offset'] + (HIDDEN - SHARD) * projected)
            files[projection + '_tail256.q8'] = model.read(SHARD * projected)
        tensor = parts['down']
        if tensor['shape'] != [HIDDEN, WIDTH] or tensor['type'] != 8:
            raise ValueError('original Q8 down projection changed')
        tail = SHARD // QK * BLOCK
        rows = []
        for neuron in range(WIDTH):
            model.seek(tensor['offset'] + (neuron + 1) * down_stride - tail)
            rows.append(model.read(tail))
        files['down_tail256.q8'] = b''.join(rows)
    if any(len(data) != SHARD * projected for data in files.values()):
        raise ValueError('truncated shard')
    return files


def main():
    parser = argparse.ArgumentParser(description="Export the pinned Layer 15 capture to stdout.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--captures", required=True, type=Path)
    args = parser.parse_args()
    expected_model='835b78ff8c298acc358d682d3bf44d620d084a4ccd4c90da07e4e1afba3349eb'
    if model_digest(args.model) != expected_model:
        raise ValueError('original GGUF is not the pinned file')
    parts = {x['part']:x for x in json.loads(args.metadata.read_text(encoding="utf-8"))['weights']}
    files = weights(args.model, parts)
    expected = {
        'vsr-zs-train-2930': '76cdc5b200674835173bce9ed14149d9807e8d369af387a85ac7e00efd0d75f2',
        'vsr-zs-train-3344': '3434772b882b0152c361ea69f8b7ec3aef64c6214741b5aa0ba67f249c29484e',
    }
    for case, identity in expected.items():
        name = case + '_ffn_norm-15.f32'
        data = (args.captures / name).read_bytes()
        if digest(data) != identity:
            raise ValueError('captured input identity changed: ' + case)
        files[name] = data
    manifest = {'model_sha256': expected_model, 'language_layer': 15, 'hidden_channels': [HIDDEN - SHARD,HIDDEN],
                'weight_origin':args.model.name, 'activation_origin':args.captures.name, 'source_tensor_meta':parts,
                'files_sha256':{name:digest(data) for name,data in files.items()}}
    files['INPUTS.json'] = (json.dumps(manifest,indent=2)+'\n').encode()
    with tarfile.open(mode='w|gz',fileobj=sys.stdout.buffer) as archive:
        for name,data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


if __name__ == '__main__':
    main()
