"""Verify the Xilinx bit header against the qualified ZCU102 build receipt."""

import argparse
import hashlib
import json
from pathlib import Path


def read_exact(file, count):
    value = file.read(count)
    if len(value) != count:
        raise ValueError('truncated bitstream header')
    return value


def read_size(file, width):
    return int.from_bytes(read_exact(file, width), 'big')


def verify(bit):
    receipt = json.loads((bit.parent / 'RESULT.json').read_bytes())
    if receipt['status'] != 'ZCU102_LOCAL_TIMING_QUALIFIED_IMAGE':
        raise ValueError('expected a qualified clock-divider build receipt')
    with bit.open('rb') as file:
        prefix = read_exact(file, read_size(file, 2))
        if prefix != bytes.fromhex('0ff00ff00ff00ff000') or read_size(file, 2) != 1:
            raise ValueError('invalid Xilinx header preamble')
        fields = {}
        for key, name in ((b'a', 'design'), (b'b', 'device'), (b'c', 'date'), (b'd', 'time')):
            if read_exact(file, 1) != key:
                raise ValueError(f'expected bitstream field {name}')
            fields[name] = read_exact(file, read_size(file, 2)).rstrip(b'\0').decode('ascii')
        if fields['device'] != 'xczu9eg-ffvb1156-2-e' or 'Version=2018.3' not in fields['design']:
            raise ValueError('unexpected device or Vivado release')
        if read_exact(file, 1) != b'e':
            raise ValueError('missing configuration payload field')
        payload_bytes = read_size(file, 4)
        if payload_bytes != bit.stat().st_size - file.tell():
            raise ValueError('configuration payload size differs from file size')
        sync = read_exact(file, min(payload_bytes, 8192)).find(bytes.fromhex('aa995566'))
        if sync < 0 or sync % 4:
            raise ValueError('missing or unaligned configuration sync word')
        file.seek(0)
        digest = hashlib.file_digest(file, 'sha256').hexdigest()

    if digest != receipt['bitstream_sha256'] or bit.stat().st_size != receipt['bitstream_bytes']:
        raise ValueError('bitstream and build receipt differ')
    return {'status': 'LOCAL_BITSTREAM_HEADER_AND_RECEIPT_PASS', **fields,
            'bitstream_bytes': receipt['bitstream_bytes'], 'configuration_payload_bytes': payload_bytes,
            'configuration_sync_payload_offset': sync, 'bitstream_sha256': digest,
            'physical_device_programmed': receipt['board_programmed']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = verify(args.image)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    main()
