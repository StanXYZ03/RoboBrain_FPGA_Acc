"""Run archived C++ framing and transport tests with deterministic synthetic data."""

import argparse
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

PACKAGE = Path(__file__).resolve().parent
PORTS = PACKAGE / "ports"
WIRE = PORTS / "layer15_fpga_shard_full_r1"
sys.path.insert(0, str(WIRE))

import shard_wire as wire


def make_frames(tag, variant):
    codes = bytes(((index + variant) % 127 - 63) & 255 for index in range(wire.GROUPS * 32))
    scales = [(1 + (group + variant) % 8) / 128 for group in range(wire.GROUPS)]
    request = wire.row_packet(tag, codes, scales)
    values = [(index % 127 - 63) / (16 << variant) for index in range(wire.OUTPUTS)]
    reply = (
        wire.HEADER.pack(wire.RESPONSE_MAGIC, tag, wire.ROW, wire.OUTPUTS)
        + wire.OUTPUT.pack(*values)
        + wire.TRAILER.pack(0, 25_000)
    )
    return request, reply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--temp-dir", type=Path)
    args = parser.parse_args()
    tests = {
        "pipeline": PORTS / "layer15_fpga_shard_transport_r2/test_board_pipeline.cpp",
        "payload": PORTS / "layer15_cosim_r1/test_shard_link_payload.cpp",
    }
    with TemporaryDirectory(prefix="ffn-archive-", dir=args.temp_dir) as temporary:
        work = Path(temporary)
        for name, path in tests.items():
            subprocess.run(
                [args.cxx, "-std=c++17", "-O2", "-pthread", "-I", str(WIRE),
                 str(path), "-o", str(work / (name + ".exe"))],
                check=True,
            )
        for index in range(2):
            request, reply = make_frames(index, index)
            (work / f"row{index}.bin").write_bytes(request)
            (work / f"golden_reply{index}.bin").write_bytes(reply)
        subprocess.run([str(work / "pipeline.exe"), str(work)], check=True)
        for rows in (40, 48):
            frames = [make_frames((0xfffffff0 + row) & 0xffffffff, row % 2) for row in range(rows)]
            batch = work / "batch.bin"
            reply = work / "reply.bin"
            batch.write_bytes(struct.pack("<II", wire.BATCH_MAGIC, rows) + b"".join(req for req, _ in frames))
            reply.write_bytes(b"".join(rep for _, rep in frames))
            subprocess.run([str(work / "payload.exe"), str(batch), str(reply)], check=True)


if __name__ == "__main__":
    main()
