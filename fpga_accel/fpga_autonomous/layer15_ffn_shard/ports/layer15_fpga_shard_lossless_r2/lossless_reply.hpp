#pragma once

#include "shard_wire.hpp"

namespace shard_lossless {

// Expand an entire response before the consumer publishes any row. The fixed
// frame returned to the wire implementation is the normal raw FPGA ABI.
inline shard_wire::Bytes expand(const shard_wire::Bytes &compressed, size_t rows, uint32_t first_tag) {
    using namespace shard_wire;
    constexpr unsigned tile_lanes = 64, tiles = outputs / tile_lanes;
    if (!rows || rows > max_batch_rows) throw std::invalid_argument("invalid packed response rows");
    Bytes raw(rows * row_reply_bytes);
    size_t pos = 0;
    const auto take = [&](size_t bytes) {
        if (bytes > compressed.size() - pos) throw std::runtime_error("truncated packed response");
        const auto *source = compressed.data() + pos;
        pos += bytes;
        return source;
    };
    for (size_t row = 0; row < rows; ++row) {
        auto *output = raw.data() + row * row_reply_bytes;
        std::memcpy(output, take(header_bytes), header_bytes);
        if (read32(output) != response_magic || read32(output+4) != first_tag + uint32_t(row) ||
            read32(output+8) != row_op || read32(output+12) != outputs) {
            throw std::runtime_error("packed response owner or geometry differs");
        }
        for (unsigned tile = 0; tile < tiles; ++tile) {
            const uint32_t directory = read32(take(4));
            const unsigned base = directory & 255;
            const bool narrow = directory & (1u << 16);
            if (((directory >> 8) & 255) != tile || bool(directory & (1u << 17)) != (tile + 1 == tiles) ||
                directory >> 18 || (!narrow && base != 0)) throw std::runtime_error("invalid packed tile directory");
            auto *dst = output + header_bytes + tile * tile_lanes * 4;
            const auto *src = take(tile_lanes * (narrow ? 28 : 32) / 8);
            if (!narrow) {
                std::memcpy(dst, src, tile_lanes * 4);
            } else {
                for (unsigned lane = 0; lane < tile_lanes; ++lane) {
                    const unsigned offset = 28 * lane;
                    const unsigned shift = offset % 32;
                    const auto *word = src + offset / 32 * 4;
                    uint64_t bits = read32(word);
                    if (shift > 4) bits |= uint64_t(read32(word+4)) << 32;
                    const uint32_t packed = uint32_t(bits >> shift) & 0xfffffffu;
                    const unsigned exponent = base + (packed >> 24);
                    if (exponent > 255) throw std::runtime_error("packed exponent overflow");
                    write32(dst + 4 * lane, (packed & 0x7fffffu) | (exponent << 23) | ((packed & 0x800000u) << 8));
                }
            }
        }
        std::memcpy(output + row_reply_bytes - trailer_bytes, take(trailer_bytes), trailer_bytes);
        validate_reply(output, row_reply_bytes, row_op, first_tag + uint32_t(row));
    }
    if (pos != compressed.size()) throw std::runtime_error("extra bytes after the packed batch");
    return raw;
}

} // namespace shard_lossless
