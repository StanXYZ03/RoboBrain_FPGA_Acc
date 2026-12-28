"""Portable reference codec for the shard DMA buffers. All words are little-endian."""

from dataclasses import dataclass
import math
import struct


LOAD, ROW = 1, 2
REQUEST_MAGIC, RESPONSE_MAGIC = 0x53464252, 0x52464252
BATCH_MAGIC = 0x42464252
GROUPS, OUTPUTS = 80, 2560
WEIGHT_BYTES = 2_088_960
ROW_BYTES = GROUPS * 36
HEADER = struct.Struct('<4I')
TRAILER = struct.Struct('<2I')
SCALE = struct.Struct('<f')
D4_SCALES = struct.Struct('<4f')
OUTPUT = struct.Struct(f'<{OUTPUTS}f')
ROW_REPLY_BYTES = HEADER.size + OUTPUT.size + TRAILER.size


@dataclass(frozen=True)
class Reply:
    service_cycles: int
    values: tuple[float, ...]


class ShardRejected(ValueError):
    pass


def frame(operation, tag, payload):
    expected = {LOAD: WEIGHT_BYTES, ROW: ROW_BYTES}.get(operation)
    if expected is None or len(payload) != expected or not 0 <= tag < 2**32:
        raise ValueError('invalid shard operation, tag or payload length')
    return HEADER.pack(REQUEST_MAGIC, operation, tag, expected // 4) + payload


def row_packet(tag, signed_q8, d4_scales):
    """Pack twenty logical 128-element blocks into 80 scale-before-values G32 records.

    The caller supplies the logical D4 arrays after verifying the native CUDA layout.
    This function does not quantize or reinterpret a raw GPU allocation.
    """
    if len(signed_q8) != GROUPS * 32 or len(d4_scales) != GROUPS:
        raise ValueError('invalid D4 activation shape')
    row = bytearray(ROW_BYTES)
    for group, scale in enumerate(d4_scales):
        if not math.isfinite(scale) or scale < 0:
            raise ValueError(f'invalid activation scale at group {group}')
        SCALE.pack_into(row, group * 36, scale or 0.0)
        bits = struct.unpack_from('<I', row, group * 36)[0]
        if 0 < bits < 0x00800000:
            raise ValueError(f'subnormal activation scale at group {group}')
        row[group * 36 + 4:(group + 1) * 36] = signed_q8[group * 32:(group + 1) * 32]
    return frame(ROW, tag, row)


def d4_row_packet(tag, native_blocks):
    """Reorder a single row of contiguous CUDA D4 blocks after checking the NX ABI."""
    block_size = 144
    if len(native_blocks) != ROW_BYTES:
        raise ValueError('invalid D4 byte extent')
    codes, scales = bytearray(), []
    for start in range(0, len(native_blocks), block_size):
        scales.extend(D4_SCALES.unpack_from(native_blocks, start))
        codes.extend(native_blocks[start + 16:start + block_size])
    return row_packet(tag, codes, scales)


def decode(packet, operation, tag):
    """Require the physical received length and an OK trailer before publishing any row."""
    words = {LOAD: 0, ROW: OUTPUTS}.get(operation)
    if words is None or len(packet) < HEADER.size + TRAILER.size or len(packet) % 4:
        raise ShardRejected('invalid operation or truncated DMA response')
    if HEADER.unpack_from(packet) != (RESPONSE_MAGIC, tag, operation, words):
        raise ShardRejected('DMA response belongs to a different command or owner')
    status, cycles = TRAILER.unpack_from(packet, len(packet) - TRAILER.size)
    if status != 0:
        raise ShardRejected(f'FPGA rejected operation {operation}/tag {tag:#010x}, status {status}')
    if len(packet) != HEADER.size + words * 4 + TRAILER.size:
        raise ShardRejected('incomplete FPGA result')
    values = OUTPUT.unpack_from(packet, HEADER.size) if words else ()
    if any(not math.isfinite(value) for value in values):
        raise ShardRejected('invalid FP32 partial from FPGA')
    return Reply(cycles, values)


def merge_batch(nx_rows, fpga_packets, first_tag):
    """Reference merge with one final FP32 rounding for each pair.

    Use a new output buffer. If any row fails, the caller discards the request and can
    run the original full NX path. No failed request mutates its input rows.
    """
    if len(nx_rows) != len(fpga_packets) or not 0 <= first_tag < 2**32:
        raise ValueError('rows, replies or tag allocator disagree')
    decoded = [decode(packet, ROW, (first_tag + row) & 0xFFFFFFFF)
               for row, packet in enumerate(fpga_packets)]
    merged = []
    for left, right in zip(nx_rows, decoded):
        if len(left) != OUTPUTS or any(not math.isfinite(value) for value in left):
            raise ValueError('invalid NX partial')
        result = OUTPUT.pack(*(nx + fpga for nx, fpga in zip(left, right.values)))
        merged.append(result)
    return merged, [reply.service_cycles for reply in decoded]
