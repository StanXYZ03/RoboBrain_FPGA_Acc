#include "shard_link_payload.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>

using shard_wire::Bytes;
using shard_wire::read32;
using shard_wire::row_reply_bytes;
using shard_wire::row_request_bytes;
using shard_wire::write32;

static void require(bool condition, const char *message) {
    if (!condition) throw std::logic_error(message);
}

static Bytes read_file(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    require(bool(input), "cannot open captured fixture");
    return {std::istreambuf_iterator<char>(input), {}};
}

struct Link {
    const Bytes &batch;
    const Bytes &expected;
    const size_t rows;
    const size_t chunk;
    const bool fail_final_send = false;
    size_t sent = 0;
    size_t received = 0;
    bool envelope = false;

    void send(const Bytes &packet) {
        if (!envelope) {
            require(packet.size() == shard_pipeline::envelope_bytes, "envelope extent");
            require(read32(packet.data()) == shard_pipeline::pipeline_magic, "envelope operation");
            require(read32(packet.data() + 4) == rows && read32(packet.data() + 8) == chunk, "envelope geometry");
            envelope = true;
            return;
        }
        const size_t count = std::min(chunk, rows - sent);
        require(shard_wire::validate_batch(packet) == count, "chunk geometry");
        require(std::equal(packet.begin() + 8, packet.end(), batch.begin() + 8 + sent * row_request_bytes),
                "request payload or identity changed");
        sent += count;
        if (fail_final_send && sent == rows) throw std::runtime_error("final send failed");
    }

    Bytes receive() {
        require(received < rows, "read beyond expected chunks");
        const auto first = expected.begin() + received * row_reply_bytes;
        const size_t count = std::min(chunk, rows - received);
        received += count;
        const size_t available_bytes = expected.end() - first;
        return {first, first + std::min(available_bytes, count * row_reply_bytes)};
    }

    Bytes exchange(bool direct) {
        auto writer = [&](const Bytes &bytes) { send(bytes); };
        auto reader = [&]() { return receive(); };
        Bytes result = direct ? shard_payload::roundtrip(batch, chunk, writer, reader) :
                               shard_pipeline::roundtrip(batch, chunk, writer, reader);
        require(sent == rows && received == rows, "batch was not exchanged");
        return result;
    }
};

static void retag(Bytes &batch, Bytes &reply, size_t rows, uint32_t first) {
    for (size_t row = 0; row < rows; ++row) {
        const uint32_t identity = first + uint32_t(row);
        write32(batch.data() + 16 + row * row_request_bytes, identity);
        write32(reply.data() + 4 + row * row_reply_bytes, identity);
    }
}

static void expect_rejected(Link link, const char *message) {
    Bytes result;
    try {
        result = link.exchange(true);
    } catch (const std::runtime_error &) {
        require(result.empty(), "published an invalid partial result");
        return;
    }
    throw std::logic_error(message);
}

static void verify(Bytes batch, Bytes expected) {
    const size_t rows = shard_wire::validate_batch(batch);
    require(rows == 40 || rows == 48, "unexpected fixture geometry");
    const uint32_t captured_first = read32(batch.data() + 16);
    const auto captured_payload = shard_wire::exact_fp32_payload(expected, rows, captured_first);
    size_t exact_batches = 0;
    for (const auto first : {captured_first, std::numeric_limits<uint32_t>::max() - 3}) {
        if (first != captured_first) retag(batch, expected, rows, first);
        for (const size_t chunk : {1, 2, 4, 7, 8}) {
            Link baseline{batch, expected, rows, chunk};
            Link direct{batch, expected, rows, chunk};
            const auto reference = shard_wire::exact_fp32_payload(baseline.exchange(false), rows, first);
            require(reference == captured_payload, "tag rollover altered the captured values");
            require(direct.exchange(true) == reference, "direct payload differs from existing path");
            ++exact_batches;
        }
    }
    Bytes bad = expected;
    write32(bad.data() + (rows - 1) * row_reply_bytes + 4, 313u);
    expect_rejected({batch, bad, rows, 7}, "accepted the wrong final tag");
    bad = expected;
    write32(bad.data() + bad.size() - shard_wire::trailer_bytes, 1);
    expect_rejected({batch, bad, rows, 7}, "accepted final failure status");
    bad = expected;
    bad.pop_back();
    expect_rejected({batch, bad, rows, 7}, "accepted a truncated final frame");
    expect_rejected({batch, expected, rows, 7, true}, "accepted a failed request writer");
    std::cout << "rows=" << rows << " exact_batches=" << exact_batches << " late_failures_rejected=4\n";
}

int main(int argc, char **argv) {
    try {
        require(argc == 3, "pass the captured batch and expected reply");
        verify(read_file(argv[1]), read_file(argv[2]));
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
