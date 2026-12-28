#pragma once

#include "shard_wire.hpp"

#include <algorithm>
#include <future>

namespace shard_pipeline {

using namespace shard_wire;
constexpr uint32_t pipeline_magic = 0x50464252;
constexpr size_t envelope_bytes = 12;

inline Bytes chunk(const Bytes &batch, size_t start, size_t rows) {
    Bytes packet(8 + rows * row_request_bytes);
    write32(packet.data(), batch_magic);
    write32(packet.data() + 4, uint32_t(rows));
    std::memcpy(packet.data() + 8, batch.data() + 8 + start * row_request_bytes,
                rows * row_request_bytes);
    return packet;
}

// A reply is provisional until every chunk of the original batch is validated.
template<class Send, class Receive>
Bytes roundtrip(const Bytes &batch, size_t chunk_rows, Send &&send, Receive &&receive) {
    const size_t total_rows = validate_batch(batch);
    if (!chunk_rows || chunk_rows > max_batch_rows) throw std::invalid_argument("invalid link chunk size");
    const uint32_t first_tag = read32(batch.data() + 16);
    Bytes envelope(envelope_bytes);
    write32(envelope.data(), pipeline_magic);
    write32(envelope.data() + 4, uint32_t(total_rows));
    write32(envelope.data() + 8, uint32_t(chunk_rows));
    send(envelope);
    auto sender = std::async(std::launch::async, [&]() {
        for (size_t start = 0; start < total_rows; start += chunk_rows) {
            send(chunk(batch, start, std::min(chunk_rows, total_rows - start)));
        }
    });
    Bytes result(total_rows * row_reply_bytes);
    for (size_t start = 0; start < total_rows; start += chunk_rows) {
        const size_t rows = std::min(chunk_rows, total_rows - start);
        const auto reply = receive();
        if (reply.size() != rows * row_reply_bytes) throw std::runtime_error("wrong link chunk reply extent");
        for (size_t row = 0; row < rows; ++row) {
            validate_reply(reply.data() + row * row_reply_bytes, row_reply_bytes, row_op, first_tag + uint32_t(start + row));
        }
        std::memcpy(result.data() + start * row_reply_bytes, reply.data(), reply.size());
    }
    sender.get();
    return result;
}

// One reader and one writer overlap with one exclusively owned DMA. Each owns a
// separate buffer. An exception ends the socket session and invalidates its batch.
template<class Receive, class Compute, class Send>
void serve(const Bytes &envelope, Receive &&receive, Compute &&compute, Send &&send) {
    if (envelope.size() != envelope_bytes || read32(envelope.data()) != pipeline_magic) {
        throw std::runtime_error("invalid link pipeline envelope");
    }
    const size_t total_rows = read32(envelope.data() + 4);
    const size_t chunk_rows = read32(envelope.data() + 8);
    if (!total_rows || total_rows > max_batch_rows || !chunk_rows || chunk_rows > max_batch_rows) {
        throw std::runtime_error("invalid link pipeline geometry");
    }
    uint32_t first_tag = 0;
    auto request = receive();
    std::future<void> writer;
    for (size_t start = 0; start < total_rows; start += chunk_rows) {
        const size_t expected = std::min(chunk_rows, total_rows - start);
        if (validate_batch(request) != expected) throw std::runtime_error("wrong link chunk request extent");
        const uint32_t tag = read32(request.data() + 16);
        if (start == 0) first_tag = tag;
        else if (tag != first_tag + uint32_t(start)) throw std::runtime_error("out-of-order link request chunk");

        std::future<Bytes> reader;
        if (start + chunk_rows < total_rows) reader = std::async(std::launch::async, [&]() { return receive(); });
        auto reply = compute(request);
        if (writer.valid()) writer.get();
        writer = std::async(std::launch::async, [&, reply = std::move(reply)]() { send(reply); });
        if (reader.valid()) request = reader.get();
    }
    writer.get();
}

} // namespace shard_pipeline
