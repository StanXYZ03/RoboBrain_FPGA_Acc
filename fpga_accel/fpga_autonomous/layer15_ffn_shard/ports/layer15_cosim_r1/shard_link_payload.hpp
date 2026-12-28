#pragma once

#include "../layer15_fpga_shard_full_r1/shard_link_pipeline.hpp"

namespace shard_payload {

// Collect replies directly into a private FP32 buffer. Expose the buffer only
// after every row has passed validation and the request writer has finished.
template<class Send, class Receive>
shard_wire::Bytes roundtrip(const shard_wire::Bytes &batch, size_t chunk_rows,
                           Send &&send, Receive &&receive) {
    using namespace shard_wire;
    const size_t total_rows = validate_batch(batch);
    if (!chunk_rows || chunk_rows > max_batch_rows) throw std::invalid_argument("invalid link chunk size");
    const uint32_t first_tag = read32(batch.data() + 16);
    Bytes envelope(shard_pipeline::envelope_bytes);
    write32(envelope.data(), shard_pipeline::pipeline_magic);
    write32(envelope.data() + 4, uint32_t(total_rows));
    write32(envelope.data() + 8, uint32_t(chunk_rows));
    send(envelope);
    auto sender = std::async(std::launch::async, [&]() {
        for (size_t start = 0; start < total_rows; start += chunk_rows) {
            send(shard_pipeline::chunk(batch, start, std::min(chunk_rows, total_rows - start)));
        }
    });

    constexpr size_t payload_bytes = outputs * sizeof(uint32_t);
    Bytes result(total_rows * payload_bytes);
    for (size_t start = 0; start < total_rows; start += chunk_rows) {
        const size_t rows = std::min(chunk_rows, total_rows - start);
        const Bytes reply = receive();
        if (reply.size() != rows * row_reply_bytes) throw std::runtime_error("wrong link chunk reply extent");
        for (size_t row = 0; row < rows; ++row) {
            const auto *part = reply.data() + row * row_reply_bytes;
            validate_reply(part, row_reply_bytes, row_op, first_tag + uint32_t(start + row));
            std::memcpy(result.data() + (start + row) * payload_bytes, part + header_bytes, payload_bytes);
        }
    }
    sender.get();
    return result;
}

} // namespace shard_payload
