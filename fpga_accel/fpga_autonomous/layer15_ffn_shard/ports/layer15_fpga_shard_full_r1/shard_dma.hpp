#pragma once

#include "shard_wire.hpp"
#include <chrono>
#include <stdexcept>

namespace shard_dma {

constexpr unsigned mm2s_base = 0x00;
constexpr unsigned s2mm_base = 0x30;
constexpr unsigned control = 0x00, status = 0x04, address_low = 0x18, address_high = 0x1c, length = 0x28;
constexpr uint32_t run = 1, halted = 1, idle = 2;
constexpr uint32_t errors = 0x4770, irq_flags = 0x7000;
constexpr size_t max_transfer = (1u << 23) - 1;

struct Buffer {
    uint8_t *cpu;
    uint64_t bus;
    size_t size;
};

// IO supplies read/write MMIO and the platform's DMA buffer synchronization.
// DMA memory and exclusive ownership are provided by the board integration.
template<class IO>
class Engine {
public:
    Engine(IO &io, Buffer tx, Buffer rx) : io_(io), tx_(tx), rx_(rx) {
        if (!valid(tx_) || !valid(rx_) ||
            (tx_.bus < rx_.bus + rx_.size && rx_.bus < tx_.bus + tx_.size)) {
            throw std::invalid_argument("DMA buffers must be aligned, disjoint and addressable");
        }
    }

    shard_wire::Bytes exchange(const shard_wire::Bytes &input, size_t reply_limit,
                               std::chrono::steady_clock::duration timeout) {
        if (poisoned_) throw std::runtime_error("DMA session must be reinitialized");
        if (input.empty() || input.size() > tx_.size || input.size() > max_transfer || input.size() % 4 ||
            reply_limit < 24 || reply_limit > rx_.size || reply_limit > max_transfer || reply_limit % 4 ||
            timeout <= std::chrono::steady_clock::duration::zero()) {
            throw std::invalid_argument("invalid AXI DMA transaction geometry");
        }
        try {
            const auto deadline = std::chrono::steady_clock::now() + timeout;
            std::memcpy(tx_.cpu, input.data(), input.size());
            io_.prepare_input(tx_, input.size());
            io_.prepare_output(rx_, reply_limit);
            prepare(s2mm_base, rx_.bus, deadline);
            prepare(mm2s_base, tx_.bus, deadline);
            io_.write(s2mm_base + length, uint32_t(reply_limit));
            io_.write(mm2s_base + length, uint32_t(input.size()));
            wait_channel(mm2s_base, idle, true, deadline);
            wait_channel(s2mm_base, idle, true, deadline);
            const size_t received = io_.read(s2mm_base + length);
            if (received < 24 || received > reply_limit || received % 4) {
                throw std::runtime_error("DMA wrote an invalid response byte count");
            }
            io_.finish_output(rx_, received);
            return shard_wire::Bytes(rx_.cpu, rx_.cpu + received);
        } catch (...) {
            // AXI DMA reset alone may leave a partially received RTL frame or weights.
            poisoned_ = true;
            throw;
        }
    }

private:
    using TimePoint = std::chrono::steady_clock::time_point;

    static bool valid(Buffer buffer) noexcept {
        constexpr uint64_t addressable = uint64_t(1) << 40;
        return buffer.cpu && buffer.bus % 16 == 0 && buffer.bus < addressable &&
               buffer.size && buffer.size <= addressable - buffer.bus;
    }

    void wait_channel(unsigned channel, uint32_t bit, bool set, TimePoint deadline) {
        while (std::chrono::steady_clock::now() < deadline) {
            const auto value = io_.read(channel + status);
            if (value & errors) throw std::runtime_error("AXI DMA reported a channel error");
            if (bool(value & bit) == set) return;
            io_.poll_pause();
        }
        throw std::runtime_error("AXI DMA timed out");
    }

    void prepare(unsigned channel, uint64_t bus, TimePoint deadline) {
        const auto state = io_.read(channel + status);
        if (state & errors || (started_ && !(state & idle))) {
            throw std::runtime_error("AXI DMA channel was active or in error before arming");
        }
        if (!(state & (halted | idle))) throw std::runtime_error("AXI DMA channel ownership or state is unknown");
        io_.write(channel + status, irq_flags);
        io_.write(channel + control, run);
        wait_channel(channel, halted, false, deadline);
        io_.write(channel + address_low, uint32_t(bus));
        io_.write(channel + address_high, uint32_t(bus >> 32));
        if (channel == mm2s_base) started_ = true;
    }

    IO &io_;
    Buffer tx_, rx_;
    bool poisoned_ = false, started_ = false;
};

} // namespace shard_dma
