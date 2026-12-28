#include "shard_wire.hpp"
#include "shard_dma.hpp"
#include "hybrid_shard_run.hpp"
#include "shard_link_pipeline.hpp"

#include <array>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iostream>
#include <iterator>
#include <mutex>
#include <string>

namespace {
using namespace shard_wire;

Bytes read(const std::string &name) {
    std::ifstream input(name, std::ios::binary);
    if (!input) throw std::runtime_error("missing fixture: " + name);
    return Bytes(std::istreambuf_iterator<char>(input), {});
}

Bytes fixture_d4(const Bytes &wire) {
    if (wire.size() != header_bytes + row_bytes) throw std::runtime_error("invalid fixture row size");
    Bytes d4(row_bytes);
    auto *dest = d4.data();
    const auto *source = wire.data() + header_bytes;
    for (size_t block = 0; block < row_bytes / 144; ++block) {
        for (size_t group = 0; group < 4; ++group) {
            std::memcpy(dest + group * 4, source, 4);
            std::memcpy(dest + 16 + group * 32, source + 4, 32);
            source += 36;
        }
        dest += 144;
    }
    return d4;
}

Bytes compare_requests(const Bytes &first, const Bytes &second) {
    const auto d4_0 = fixture_d4(first);
    const auto d4_1 = fixture_d4(second);
    Bytes transposed;
    transposed.reserve(row_bytes * 2);
    for (size_t start = 0; start < row_bytes; start += 144) {
        transposed.insert(transposed.end(), d4_0.begin() + start, d4_0.begin() + start + 144);
        transposed.insert(transposed.end(), d4_1.begin() + start, d4_1.begin() + start + 144);
    }
    if (encode_d4(d4_0.data(), d4_0.size(), 0xffffffff) != first ||
        encode_d4(transposed.data(), transposed.size(), 0xffffffff, 0) != first ||
        encode_d4(transposed.data(), transposed.size(), 0, 1) != second) {
        throw std::runtime_error("wire format diverged");
    }
    Bytes expected(8);
    write32(expected.data(), batch_magic);
    write32(expected.data() + 4, 2);
    expected.insert(expected.end(), first.begin(), first.end());
    expected.insert(expected.end(), second.begin(), second.end());
    if (encode_batch(transposed.data(), transposed.size(), 0xffffffff) != expected) {
        throw std::runtime_error("batch header or embedded row framing diverged");
    }
    const Bytes max_rows(max_batch_rows * row_bytes);
    const auto batch = encode_batch(max_rows.data(), max_rows.size(), 100);
    if (batch.size() != 8 + max_batch_rows * row_request_bytes || read32(batch.data() + 4) != max_batch_rows ||
        read32(batch.data() + 8 + (max_batch_rows - 1) * row_request_bytes + 8) != 100 + max_batch_rows - 1) {
        throw std::runtime_error("maximum batch tag or length differs from RTL contract");
    }
    const Bytes oversize((max_batch_rows + 1) * row_bytes);
    bool rejected = false;
    try {
        encode_batch(oversize.data(), oversize.size(), 100);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    if (!rejected) throw std::runtime_error("oversized batch was accepted");
    return transposed;
}

struct DmaFixture {
    std::array<uint32_t, 24> registers{};
    uint8_t *rx = nullptr;
    Bytes reply;
    bool armed = false, fault = false, input_synced = false, output_prepared = false;

    DmaFixture(uint8_t *response, const Bytes &packet) : rx(response), reply(packet) {
        registers[0x04 / 4] = registers[0x34 / 4] = 1;
    }
    uint32_t read(unsigned offset) const { return registers.at(offset / 4); }
    void write(unsigned offset, uint32_t value) {
        if (offset == 0x04 || offset == 0x34) return;
        registers.at(offset / 4) = value;
        if (offset == 0x00 || offset == 0x30) registers[(offset + 4) / 4] &= ~1u;
        if (offset == 0x58) armed = true;
        if (offset == 0x28) {
            if (!armed || !input_synced || !output_prepared) throw std::logic_error("incorrect DMA submission order");
            if (reply.size() > registers[0x58 / 4]) throw std::logic_error("DMA fixture buffer too short");
            if (fault) {
                registers[0x34 / 4] = 0x10;
            } else {
                std::memcpy(rx, reply.data(), reply.size());
                registers[0x58 / 4] = uint32_t(reply.size());
                registers[0x34 / 4] = 2;
            }
            registers[0x04 / 4] = 2;
            armed = input_synced = output_prepared = false;
        }
    }
    void prepare_input(shard_dma::Buffer, size_t) { input_synced = true; }
    void prepare_output(shard_dma::Buffer, size_t) { output_prepared = true; }
    void finish_output(shard_dma::Buffer, size_t) const {}
    void poll_pause() const {}
};

void compare_dma(const Bytes &request, const Bytes &response) {
    Bytes tx(request.size()), rx(response.size());
    DmaFixture device(rx.data(), response);
    shard_dma::Engine<DmaFixture> engine(device, {tx.data(), 0x108100000ull, tx.size()},
                                               {rx.data(), 0x108200000ull, rx.size()});
    const auto deadline = std::chrono::seconds(1);
    const auto packet = engine.exchange(request, rx.size(), deadline);
    if (packet != response || tx != request || device.read(0x1c) != 1 || device.read(0x4c) != 1) {
        throw std::runtime_error("DMA frame or high address programming diverged");
    }
    device.fault = true;
    unsigned rejected = 0;
    for (int i = 0; i < 2; ++i) {
        try {
            engine.exchange(request, rx.size(), deadline);
        } catch (const std::runtime_error &) {
            ++rejected;
        }
    }
    if (rejected != 2) throw std::runtime_error("failed DMA session remained available");
}

struct Frames {
    std::mutex lock;
    std::condition_variable available;
    std::deque<Bytes> queue;

    void send(const Bytes &bytes) {
        std::lock_guard<std::mutex> held(lock);
        queue.push_back(bytes);
        available.notify_one();
    }

    Bytes receive() {
        std::unique_lock<std::mutex> held(lock);
        if (!available.wait_for(held, std::chrono::seconds(2), [&]() { return !queue.empty(); })) {
            throw std::runtime_error("mock link stage did not progress");
        }
        Bytes bytes = std::move(queue.front());
        queue.pop_front();
        return bytes;
    }
};

void compare_link_pipeline(const Bytes &batch, const std::vector<Bytes> &replies, const Bytes &joined) {
    Frames outbound, inbound;
    std::promise<void> second_received, first_sent;
    auto received = second_received.get_future();
    auto sent = first_sent.get_future();
    auto board = std::async(std::launch::async, [&]() {
        const auto envelope = outbound.receive();
        shard_pipeline::serve(envelope, [&]() {
            auto request = outbound.receive();
            if (read32(request.data() + 16) == 0) second_received.set_value();
            return request;
        }, [&](const Bytes &request) {
            const size_t row = read32(request.data() + 16) == 0;
            if (request != shard_pipeline::chunk(batch, row, 1) ||
                (row ? sent : received).wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
                throw std::runtime_error("link chunk did not overlap the neighboring DMA");
            }
            return replies[row];
        }, [&](const Bytes &reply) {
            inbound.send(reply);
            if (read32(reply.data() + 4) == 0xffffffff) first_sent.set_value();
        });
    });
    const auto actual = shard_pipeline::roundtrip(batch, 1, [&](const Bytes &frame) { outbound.send(frame); },
                                                  [&]() { return inbound.receive(); });
    board.get();
    if (actual != joined) throw std::runtime_error("ordered wire pipeline changed the reply");

    size_t received_count = 0;
    bool failed = false;
    try {
        shard_pipeline::roundtrip(batch, 1, [](const Bytes &) {}, [&]() {
            ++received_count;
            return replies[0]; // The late reply belongs to the first chunk.
        });
    } catch (const std::runtime_error &) {
        failed = true;
    }
    if (!failed || received_count != 2) throw std::runtime_error("link pipeline published a stale late reply");
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        const auto root = std::string(argv[1]) + '/';
        const auto native_d4 = compare_requests(read(root + "row0.bin"), read(root + "row1.bin"));
        std::vector<Bytes> replies{read(root + "golden_reply0.bin"), read(root + "golden_reply1.bin")};
        compare_dma(read(root + "row0.bin"), replies[0]);
        Bytes joined = replies[0];
        joined.insert(joined.end(), replies[1].begin(), replies[1].end());
        auto expected = read(root + "merged.bin");
        std::vector<float> nx(2 * outputs);
        for (size_t i = 0; i < nx.size(); ++i) nx[i] = (128 - int(i % outputs % 257)) / 4096.0f;
        const auto result = merge_batch(nx, joined, 0xffffffff);
        if (expected.size() != result.size() * sizeof(float) ||
            std::memcmp(result.data(), expected.data(), expected.size()) != 0) {
            throw std::runtime_error("merged FP32 differs from reference");
        }
        const uint32_t cycles = validate_reply(replies[0].data(), replies[0].size(), row_op, 0xffffffff);
        if (cycles != 25000) throw std::runtime_error("trailer cycle count differs");
        compare_link_pipeline(encode_batch(native_d4.data(), native_d4.size(), 0xffffffff), replies, joined);
        const auto fpga_values = exact_fp32_payload(joined, 2, 0xffffffff);
        for (size_t row = 0; row < 2; ++row) {
            if (std::memcmp(fpga_values.data() + row * outputs * 4, replies[row].data() + header_bytes, outputs * 4)) {
                throw std::runtime_error("contiguous device payload changed the FP32 bit patterns");
            }
        }
        std::promise<void> nx_started;
        auto nx_active = nx_started.get_future();
        const auto timed = hybrid_shard::run(native_d4, 0xffffffff,
            [&](const Bytes &packet) {
                if (nx_active.wait_for(std::chrono::seconds(1)) != std::future_status::ready ||
                    packet != encode_batch(native_d4.data(), native_d4.size(), 0xffffffff)) {
                    throw std::runtime_error("parallel route blocked the NX branch or mangled the packet");
                }
                return joined;
            }, [&]() { nx_started.set_value(); return nx; });
        if (timed.data != result) throw std::runtime_error("hybrid route output diverged");
        joined[joined.size() - trailer_bytes] = 3;
        bool transaction_failed = false;
        try {
            merge_batch(nx, joined, 0xffffffff);
        } catch (const std::runtime_error &) {
            transaction_failed = true;
        }
        if (!transaction_failed) throw std::runtime_error("bad second row was accepted");
        std::cout << "HOST_CPP_WIRE_PASS q8_rows=2 merged_f32=5120 max_batch_rows=96 rejected_batches=3 dma_fixture=pass parallel_route_fixture=pass link_pipeline_fixture=pass\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
