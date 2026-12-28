#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace shard_wire {

constexpr uint32_t load_op = 1;
constexpr uint32_t row_op = 2;
constexpr uint32_t request_magic = 0x53464252;
constexpr uint32_t response_magic = 0x52464252;
constexpr uint32_t batch_magic = 0x42464252;
constexpr size_t outputs = 2560;
constexpr size_t row_bytes = 2880;
constexpr size_t weight_bytes = 2088960;
constexpr size_t max_batch_rows = 96;
constexpr size_t header_bytes = 16;
constexpr size_t trailer_bytes = 8;
constexpr size_t row_request_bytes = header_bytes + row_bytes;
constexpr size_t row_reply_bytes = header_bytes + outputs * 4 + trailer_bytes;

using Bytes = std::vector<uint8_t>;

inline uint32_t read32(const uint8_t *p) noexcept {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

inline void write32(uint8_t *p, uint32_t value) noexcept {
    for (unsigned i = 0; i < 4; ++i) p[i] = uint8_t(value >> (i * 8));
}

inline Bytes request(uint32_t op, uint32_t tag, size_t body_size) {
    if ((op == load_op && body_size == weight_bytes) || (op == row_op && body_size == row_bytes)) {
        Bytes packet(header_bytes + body_size);
        write32(packet.data(), request_magic);
        write32(packet.data() + 4, op);
        write32(packet.data() + 8, tag);
        write32(packet.data() + 12, uint32_t(body_size / 4));
        return packet;
    }
    throw std::invalid_argument("invalid request shape");
}

inline Bytes encode_d4(const uint8_t *d4, size_t bytes, uint32_t tag, size_t row = 0) {
    const size_t rows = bytes / row_bytes;
    if (!d4 || bytes % row_bytes || row >= rows) throw std::invalid_argument("invalid CUDA D4 extent or row");
    auto packet = request(row_op, tag, row_bytes);
    auto *group = packet.data() + header_bytes;
    for (size_t step = 0; step < row_bytes; step += 144) {
        // The CUDA y operand stores each K block across all rows before the next K block.
        const uint8_t *block = d4 + step * rows + row * 144;
        for (unsigned g = 0; g < 4; ++g) {
            const uint32_t scale = read32(block + 4 * g);
            const uint32_t magnitude = scale & 0x7fffffffu;
            if (((scale >> 31) && magnitude) || (magnitude && magnitude < 0x00800000u) || magnitude >= 0x7f800000u) {
                throw std::invalid_argument("invalid scale in CUDA D4 input");
            }
            write32(group, magnitude);
            std::memcpy(group + 4, block + 16 + 32 * g, 32);
            group += 36;
        }
    }
    return packet;
}

inline Bytes encode_batch(const uint8_t *d4, size_t bytes, uint32_t first_tag) {
    const size_t rows = bytes / row_bytes;
    if (!d4 || bytes % row_bytes || rows == 0 || rows > max_batch_rows) throw std::invalid_argument("invalid DMA batch extent");
    Bytes result(8 + rows * row_request_bytes);
    write32(result.data(), batch_magic);
    write32(result.data() + 4, uint32_t(rows));
    for (size_t row = 0; row < rows; ++row) {
        const auto packet = encode_d4(d4, bytes, first_tag + uint32_t(row), row);
        std::memcpy(result.data() + 8 + row_request_bytes * row, packet.data(), packet.size());
    }
    return result;
}

inline size_t validate_batch(const Bytes &batch) {
    if (batch.size() < 8 || read32(batch.data()) != batch_magic) {
        throw std::runtime_error("invalid batch header");
    }
    const size_t rows = read32(batch.data() + 4);
    if (!rows || rows > max_batch_rows || batch.size() != 8 + rows * row_request_bytes) {
        throw std::runtime_error("invalid batch extent");
    }
    const uint32_t first_tag = read32(batch.data() + 16);
    for (size_t row = 0; row < rows; ++row) {
        const auto *packet = batch.data() + 8 + row * row_request_bytes;
        if (read32(packet) != request_magic || read32(packet + 4) != row_op ||
            read32(packet + 8) != first_tag + uint32_t(row) || read32(packet + 12) != row_bytes / 4) {
            throw std::runtime_error("batch contains an invalid row header");
        }
    }
    return rows;
}

inline uint32_t validate_reply(const uint8_t *data, size_t bytes, uint32_t op, uint32_t tag) {
    if ((op != load_op && op != row_op) || bytes < header_bytes + trailer_bytes || bytes % 4) {
        throw std::runtime_error("invalid DMA completion extent");
    }
    const uint32_t data_words = op == row_op ? outputs : 0;
    if (read32(data) != response_magic || read32(data + 4) != tag ||
        read32(data + 8) != op || read32(data + 12) != data_words) {
        throw std::runtime_error("DMA completion does not belong to the requested row");
    }
    if (read32(data + bytes - trailer_bytes) != 0 || bytes != header_bytes + data_words * 4 + trailer_bytes) {
        throw std::runtime_error("failed or incomplete FPGA result");
    }
    return read32(data + bytes - 4);
}

inline Bytes exact_fp32_payload(const Bytes &reply, size_t rows, uint32_t first_tag) {
    if (!rows || rows > max_batch_rows || reply.size() != rows * row_reply_bytes) {
        throw std::invalid_argument("FPGA reply does not contain the expected rows");
    }
    constexpr size_t row_payload = outputs * 4;
    Bytes data(rows * row_payload);
    for (size_t row = 0; row < rows; ++row) {
        const auto *part = reply.data() + row_reply_bytes * row;
        validate_reply(part, row_reply_bytes, row_op, first_tag + uint32_t(row));
        std::memcpy(data.data() + row_payload * row, part + header_bytes, row_payload);
    }
    return data;
}

inline void merge_row(const uint8_t *data, const float *nx, float *result) {
    static_assert(sizeof(float) == 4, "wire format requires binary32");
    for (size_t col = 0; col < outputs; ++col) {
        const uint32_t bits = read32(data + 4 * col);
        float fpga;
        std::memcpy(&fpga, &bits, sizeof(fpga));
        const float combined = nx[col] + fpga;
        if (!std::isfinite(combined)) throw std::runtime_error("invalid merged FP32 value");
        result[col] = combined;
    }
}

inline std::vector<float> merge_batch(const std::vector<float> &nx, const Bytes &reply, uint32_t first_tag) {
    const size_t rows = nx.size() / outputs;
    if (!rows || rows > max_batch_rows || nx.size() % outputs || reply.size() != rows * row_reply_bytes) {
        throw std::invalid_argument("NX rows and FPGA response count disagree");
    }
    std::vector<float> result(nx.size());
    for (size_t row = 0; row < rows; ++row) {
        const auto *part = reply.data() + row_reply_bytes * row;
        validate_reply(part, row_reply_bytes, row_op, first_tag + uint32_t(row));
        merge_row(part + header_bytes, nx.data() + row * outputs, result.data() + row * outputs);
    }
    return result;
}

} // namespace shard_wire
