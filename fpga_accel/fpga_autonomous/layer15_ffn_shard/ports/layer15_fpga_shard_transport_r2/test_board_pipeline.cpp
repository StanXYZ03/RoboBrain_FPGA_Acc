#include "shard_board_pipeline.hpp"

#include <fstream>
#include <iostream>
#include <set>

using namespace shard_wire;

namespace {

void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

Bytes read(const std::string &file, size_t size) {
    Bytes data(size);
    std::ifstream in(file, std::ios::binary);
    check(bool(in.read(reinterpret_cast<char *>(data.data()), size)), "truncated fixture");
    check(in.peek() == std::char_traits<char>::eof(), "extra fixture bytes");
    return data;
}

Bytes make_envelope(size_t rows, size_t chunk_rows) {
    Bytes payload(shard_pipeline::envelope_bytes);
    write32(payload.data(), shard_pipeline::pipeline_magic);
    write32(payload.data() + 4, uint32_t(rows));
    write32(payload.data() + 8, uint32_t(chunk_rows));
    return payload;
}

void compare(const Bytes &batch, size_t rows, size_t chunk_rows, const Bytes &golden) {
    const auto envelope = make_envelope(rows, chunk_rows);
    const auto owner = std::this_thread::get_id();
    std::vector<Bytes> sent;
    std::set<std::thread::id> readers, writers;
    size_t received = 0;
    size_t computed = 0;
    const auto receive = [&]() {
        readers.insert(std::this_thread::get_id());
        check(received < rows, "received too many chunks");
        const auto count = std::min(chunk_rows, rows - received);
        auto request = shard_pipeline::chunk(batch, received, count);
        received += count;
        return request;
    };
    const auto compute = [&](const Bytes &request) {
        check(std::this_thread::get_id() == owner, "DMA owner changed");
        const auto count = std::min(chunk_rows, rows - computed);
        check(request == shard_pipeline::chunk(batch, computed, count), "request or wrap tag changed");
        const auto first = golden.begin() + computed * row_reply_bytes;
        computed += count;
        return Bytes(first, first + count * row_reply_bytes);
    };
    const auto send = [&](const Bytes &reply) {
        writers.insert(std::this_thread::get_id());
        sent.push_back(reply);
    };

    shard_board_pipeline::serve(envelope, receive, compute, send);
    const auto new_sent = std::move(sent);
    const size_t chunks = (rows + chunk_rows - 1) / chunk_rows;
    check(received == rows && computed == rows && new_sent.size() == chunks, "row count changed");
    check(readers.count(owner) == 1 && readers.size() == (chunks == 1 ? 1 : 2), "reader was recreated");
    check(writers.count(owner) == 1 && writers.size() == (chunks == 1 ? 1 : 2), "writer was recreated");

    sent.clear();
    received = computed = 0;
    shard_pipeline::serve(envelope, receive, compute, send);
    check(sent == new_sent, "new transport changed reply bytes or chunk boundaries");
}

void reject_failures(const Bytes &batch, const Bytes &reply) {
    const auto envelope = make_envelope(4, 1);
    const std::string expected[] = {"receive", "DMA", "send", "out-of-order link request chunk"};
    for (int failure = 0; failure < 4; ++failure) {
        size_t received = 0, sent = 0, computed = 0;
        bool failed = false;
        try {
            shard_board_pipeline::serve(envelope, [&]() {
                const size_t row = received++;
                if (failure == 0 && row == 1) throw std::runtime_error("receive");
                return shard_pipeline::chunk(batch, failure == 3 && row == 1 ? 0 : row, 1);
            }, [&](const Bytes &) {
                ++computed;
                if (failure == 1 && computed == 2) throw std::runtime_error("DMA");
                return reply;
            }, [&](const Bytes &) {
                ++sent;
                if (failure == 2 && sent == 1) throw std::runtime_error("send");
            });
        } catch (const std::runtime_error &error) {
            failed = error.what() == expected[failure];
        }
        check(failed && computed <= 2 && sent <= 1 && received <= 3, "failed batch continued");
    }
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        const std::string base = std::string(argv[1]) + '/';
        const Bytes request[] = {read(base + "row0.bin", row_request_bytes), read(base + "row1.bin", row_request_bytes)};
        const Bytes response[] = {read(base + "golden_reply0.bin", row_reply_bytes), read(base + "golden_reply1.bin", row_reply_bytes)};
        constexpr uint32_t tag = 0xfffffff0;
        for (size_t rows : {size_t(40), size_t(48), max_batch_rows}) {
            Bytes batch(8 + rows * row_request_bytes), golden(rows * row_reply_bytes);
            write32(batch.data(), batch_magic);
            write32(batch.data() + 4, uint32_t(rows));
            for (size_t row = 0; row < rows; ++row) {
                auto *in = batch.data() + 8 + row * row_request_bytes;
                auto *out = golden.data() + row * row_reply_bytes;
                std::memcpy(in, request[row % 2].data(), row_request_bytes);
                std::memcpy(out, response[row % 2].data(), row_reply_bytes);
                write32(in + 8, tag + uint32_t(row));
                write32(out + 4, tag + uint32_t(row));
            }
            for (size_t chunk_rows : {size_t(1), size_t(2), size_t(7), rows}) {
                compare(batch, rows, chunk_rows, golden);
            }
            if (rows == 40) reject_failures(batch, response[0]);
        }
        std::cout << "PASS 12 legacy comparisons, 4 failure paths, 40/48/96 rows, tag wrap, short tails and bounded workers\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
