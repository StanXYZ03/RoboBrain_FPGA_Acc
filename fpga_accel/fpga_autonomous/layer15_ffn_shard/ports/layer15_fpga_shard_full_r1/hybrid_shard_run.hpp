#pragma once

#include "shard_wire.hpp"

#include <chrono>
#include <future>
#include <utility>

namespace hybrid_shard {

struct TimedRows {
    std::vector<float> data;
    std::chrono::nanoseconds pack, link_and_board, nx_branch, merge, total_after_quant;
};

struct TimedReply {
    shard_wire::Bytes reply;
    std::chrono::nanoseconds pack, link_and_board, nx_branch;
};

// Begin the physical shard exchange and run the device-side prefix concurrently.
// Roundtrip must enforce a transport deadline.
template<class Roundtrip, class NxPrefix>
TimedReply dispatch(const shard_wire::Bytes &native_d4, uint32_t first_tag,
                    Roundtrip &&roundtrip, NxPrefix &&nx_prefix) {
    using Clock = std::chrono::steady_clock;
    struct FpgaPhase { shard_wire::Bytes reply; Clock::time_point begin, sent, received; };
    auto fpga = std::async(std::launch::async, [&]() {
        const auto preparing = Clock::now();
        auto packet = shard_wire::encode_batch(native_d4.data(), native_d4.size(), first_tag);
        const auto sending = Clock::now();
        auto reply = roundtrip(packet);
        return FpgaPhase{std::move(reply), preparing, sending, Clock::now()};
    });
    const auto nx_begin = Clock::now();
    nx_prefix();
    const auto nx_complete = Clock::now();
    auto transaction = fpga.get();
    return {std::move(transaction.reply), transaction.sent - transaction.begin, transaction.received - transaction.sent,
            nx_complete - nx_begin};
}

// Host merge is used by the portable wire fixture. The Linux replay can keep
// the NX prefix resident and use dispatch directly for a device-side merge.
template<class Roundtrip, class NxPrefix>
TimedRows run(const shard_wire::Bytes &native_d4, uint32_t first_tag,
              Roundtrip &&roundtrip, NxPrefix &&nx_prefix) {
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    std::vector<float> nx;
    auto transaction = dispatch(native_d4, first_tag, std::forward<Roundtrip>(roundtrip), [&]() { nx = nx_prefix(); });
    const auto merge_begin = Clock::now();
    auto merged = shard_wire::merge_batch(nx, transaction.reply, first_tag);
    const auto complete = Clock::now();
    return {std::move(merged), transaction.pack, transaction.link_and_board,
            transaction.nx_branch, complete - merge_begin, complete - begin};
}

} // namespace hybrid_shard
