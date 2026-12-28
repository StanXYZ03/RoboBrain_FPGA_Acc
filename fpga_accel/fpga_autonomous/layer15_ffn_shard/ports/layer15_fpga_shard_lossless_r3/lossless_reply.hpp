#pragma once

#include "shard_wire.hpp"

namespace shard_lossless {

constexpr unsigned tile_lanes = 64;
constexpr unsigned tiles = shard_wire::outputs / tile_lanes;
constexpr size_t packed_row_limit = shard_wire::row_reply_bytes + 4 * tiles;

template<bool IncludeFraming>
shard_wire::Bytes decode(const shard_wire::Bytes &compressed, size_t rows, uint32_t first_tag) {
    using namespace shard_wire;
    constexpr size_t stride = IncludeFraming ? row_reply_bytes : outputs * sizeof(float);
    constexpr size_t body_offset = IncludeFraming ? header_bytes : 0;
    if (!rows || rows > max_batch_rows || compressed.size() > rows * packed_row_limit) {
        throw std::invalid_argument("invalid packed response extent");
    }
    Bytes result(rows * stride);
    size_t pos = 0;
    const auto take = [&](size_t bytes) {
        if (bytes > compressed.size() - pos) throw std::runtime_error("truncated packed response");
        const auto *source = compressed.data() + pos;
        pos += bytes;
        return source;
    };
    for (size_t row = 0; row < rows; ++row) {
        auto *dst = result.data() + row * stride;
        const auto *header = take(header_bytes);
        if (read32(header) != response_magic || read32(header + 4) != first_tag + uint32_t(row) ||
            read32(header + 8) != row_op || read32(header + 12) != outputs) {
            throw std::runtime_error("packed response owner or geometry differs");
        }
        if constexpr (IncludeFraming) std::memcpy(dst, header, header_bytes);
        for (unsigned tile = 0; tile < tiles; ++tile) {
            const uint32_t directory = read32(take(4));
            const unsigned base = directory & 255;
            const bool narrow = directory & (1u << 16);
            if (((directory >> 8) & 255) != tile || bool(directory & (1u << 17)) != (tile + 1 == tiles) ||
                directory >> 18 || (!narrow && base != 0)) throw std::runtime_error("invalid packed tile directory");
            auto *payload = dst + body_offset + tile * tile_lanes * 4;
            const auto *src = take(tile_lanes * (narrow ? 28 : 32) / 8);
            if (!narrow) {
                std::memcpy(payload, src, tile_lanes * 4);
                continue;
            }
            for (unsigned lane = 0; lane < tile_lanes; ++lane) {
                const unsigned offset = 28 * lane;
                const unsigned shift = offset % 32;
                const auto *word = src + offset / 32 * 4;
                uint64_t bits = read32(word);
                if (shift > 4) bits |= uint64_t(read32(word + 4)) << 32;
                const uint32_t packed = uint32_t(bits >> shift) & 0xfffffffu;
                const unsigned exponent = base + (packed >> 24);
                if (exponent > 255) throw std::runtime_error("packed exponent overflow");
                write32(payload + 4 * lane, (packed & 0x7fffffu) | (exponent << 23) | ((packed & 0x800000u) << 8));
            }
        }
        const auto *trailer = take(trailer_bytes);
        if (read32(trailer) != 0) throw std::runtime_error("failed packed row");
        if constexpr (IncludeFraming) std::memcpy(dst + stride - trailer_bytes, trailer, trailer_bytes);
    }
    if (pos != compressed.size()) throw std::runtime_error("extra bytes after the packed batch");
    return result;
}

// The GPU merge takes the FP32 payload. Its caller receives no bytes until
// all frame lengths, tags, tile indices and status trailers have been checked.
inline shard_wire::Bytes fp32_payload(const shard_wire::Bytes &compressed, size_t rows, uint32_t first_tag) {
    return decode<false>(compressed, rows, first_tag);
}

inline shard_wire::Bytes expand(const shard_wire::Bytes &compressed, size_t rows, uint32_t first_tag) {
    return decode<true>(compressed, rows, first_tag);
}

} // namespace shard_lossless
