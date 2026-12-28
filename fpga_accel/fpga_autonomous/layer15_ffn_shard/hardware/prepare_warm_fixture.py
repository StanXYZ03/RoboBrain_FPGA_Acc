"""Rebuild the archived warm RTL fixture from separately authorized inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import struct


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


HEADER = struct.Struct('<4I')
TRAILER = struct.Struct('<2I')
REQ = 2896
REP = 10264
BLOCK = 34
LANES = 64


def read_json(path):
    return json.loads(path.read_bytes())


def pinned_binary(directory, name, fingerprints):
    path = directory/name
    if sha(path) != fingerprints[name]:
        raise ValueError(f'fixture file differs from manifest: {path}')
    return path.read_bytes()


def preload(out, rtl_pins, wire, rtl):
    weights = pinned_binary(wire, 'load.bin', read_json(wire/'RESULT.json')['output_sha256'])
    if HEADER.unpack_from(weights)[:2] != (0x53464252, 1) or HEADER.unpack_from(weights)[3] != 522240:
        raise ValueError('invalid cold load fixture')
    raw = weights[HEADER.size:]
    if len(raw) != 960*LANES*BLOCK:
        raise ValueError('invalid bank layout')
    wide_dump = (rtl/'weights.hex').read_text().splitlines()
    if sha(rtl/'weights.hex') != rtl_pins['weights.hex'] or raw != b''.join(
        int(line,16).to_bytes(LANES*BLOCK,'little') for line in wide_dump
    ):
        raise ValueError('cold stream and real RTL fixture have different weights')
    banks = [[] for _ in range(LANES)]
    for tile in range(960):
        for lane, words in enumerate(banks):
            scale, *codes = struct.unpack_from('<H32B',raw,(tile*LANES+lane)*BLOCK)
            for beat in range(8):
                word = sum(codes[beat+8*segment] << (8*segment) for segment in range(4))
                word |= ((scale >> (2*beat)) & 3) << 32
                words.append(f'{word:09x}\n')
    for lane, words in enumerate(banks):
        (out/f'bank{lane:02d}.hex').write_text(''.join(words),encoding='ascii')


def make_frames(out, captures):
    manifest = read_json(captures/'RESULT.json')
    tx, rx, selections = bytearray(), bytearray(), []
    for cid, rows in (('vsr-zs-train-2930', 7), ('vsr-zs-train-3344', 8)):
        requests = pinned_binary(captures, f'{cid}_batch.bin', manifest['output_sha256'])
        replies = pinned_binary(captures, f'{cid}_expected_reply.bin', manifest['output_sha256'])
        kind, count = struct.unpack_from('<2I', requests)
        ids = manifest['cases'][cid]['selected_capture_rows']
        if kind != 0x42464252 or len(ids) != count or len(requests) != 8+count*REQ or len(replies) != count*REP:
            raise ValueError(f'wrong warm fixture geometry: {cid}')
        for index in range(rows):
            request = bytearray(requests[8+index*REQ:8+(index+1)*REQ])
            reply = bytearray(replies[index*REP:(index+1)*REP])
            req_magic, req_op, req_tag, req_words = HEADER.unpack_from(request)
            if (req_magic,req_op,req_words) != (0x53464252,2,720) or HEADER.unpack_from(reply) != (
                0x52464252,req_tag,2,2560
            ) or TRAILER.unpack_from(reply, len(reply)-TRAILER.size)[0]:
                raise ValueError(f'wrong expected row identity: {cid}, {index}')
            tag = (0xfffffff8+len(selections)) & 0xffffffff
            struct.pack_into('<I', request, 8, tag)
            struct.pack_into('<I', reply, 4, tag)
            tx.extend(request)
            rx.extend(reply)
            selections.append({'capture':cid, 'row':ids[index], 'row_tag':tag})
    for filename, frames in (('warm_requests.hex',tx),('warm_replies.hex',rx)):
        (out/filename).write_text(''.join(f'{word:08x}\n' for (word,) in struct.iter_unpack('<I',frames)),encoding='ascii')
    return selections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--cold-rtl", required=True, type=Path, help="directory with START.json and weights.hex")
    parser.add_argument("--wire", required=True, type=Path, help="directory with RESULT.json and load.bin")
    parser.add_argument("--captures", required=True, type=Path, help="directory with RESULT.json and the captured batch/reply files")
    args = parser.parse_args()
    pins = read_json(args.cold_rtl / "START.json")["source_sha256"]
    args.build.mkdir(parents=True, exist_ok=True)
    preload(args.build, pins, args.wire, args.cold_rtl)
    make_frames(args.build, args.captures)


if __name__ == "__main__":
    main()
